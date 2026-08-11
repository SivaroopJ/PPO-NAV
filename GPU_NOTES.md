# Would a GPU make this faster?

**Short answer: no, twice over.** It cannot run on this machine's GPUs at all, and even on a
working modern GPU it would buy almost nothing for this workload — the tensor math is roughly
a tenth of the wall clock. The measured 2.2× speedup available right now comes from turning
down TensorBoard logging, not from hardware.

All numbers below were measured on this machine on 2026-08-11.

---

## 1. Why it cannot run here — two independent blockers

```
$ nvidia-smi
NVIDIA-SMI 470.239.06   Driver Version: 470.239.06   CUDA Version: 11.4
GPU 0: Tesla K80    11441MiB
GPU 1: Tesla K80    11441MiB

$ python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())"
2.13.0+cu130 13.0 ['sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120']
```

**Blocker 1 — the driver is far too old.** The installed torch is built against CUDA 13.0;
the 470 driver branch tops out at CUDA 11.4. This is the error you already see on every run:
*"The NVIDIA driver on your system is too old (found version 11040)."* Fixing it means
upgrading a system driver, which is off-limits on this box and belongs to the sysadmins.

**Blocker 2 — the GPUs are too old for any modern PyTorch, and this one cannot be fixed at
all.** A Tesla K80 is Kepler, compute capability **3.7**. The installed torch compiles only
for `sm_75` and up (Turing onward). PyTorch dropped Kepler years ago. So even if the driver
were upgraded tomorrow, this torch would refuse to launch a kernel on a K80.

The only way to use these two cards is to downgrade to a PyTorch old enough to ship `sm_37`
kernels — roughly torch 1.12/1.13 with a cu11x build. That would drag the whole stack
backwards: gymnasium 1.3.0 and numpy 2.x would both need downgrading, `AutoresetMode` would
disappear (it is a gymnasium 1.0 feature), and the truncation-bootstrapping design that this
entire project rests on would have to be rewritten. **Not worth it, and the performance
analysis below says there is nothing to win anyway.**

Note also that a K80 is *slower than this machine's CPU* for 64-wide MLPs. It is a 2014 card
with no tensor cores, ~0.09 TFLOPS FP64 per die and a 562 MHz base clock; its value was
memory bandwidth for large batches, which is the opposite of this workload.

---

## 2. Would it be faster if it *did* work?

Barely, and that is a property of PPO on small MLPs, not of this implementation.

### 2.1 Where the time actually goes

`cProfile` over 102,400 steps of `configs/gridnav_v0.yaml` (8 envs, batch 1024, 100 updates):

| component | time | share |
|---|---|---|
| blocked on a thread lock (TensorBoard writer queue + CSV flush) | 66.3 s | **49%** |
| vector env stepping (`SyncVectorEnv.step` → `GridNavEnv.step`) | 24.2 s | 18% |
| **all torch math** (linear, backward, tanh, logsumexp, Adam, multinomial) | **~12.8 s** | **~9%** |
| everything else (Python glue, GAE, buffer writes, tensor conversions) | ~32 s | 24% |

Only the third row is a GPU's business. **Amdahl's law caps the speedup at ~1.1×** even if
the GPU made every matmul instantaneous — and it would not, because:

### 2.2 The rollout runs at batch 8

Microbenchmark, same config, 2 CPU threads:

| operation | CPU time |
|---|---|
| `envs.step()`, 8 envs | 806 µs |
| policy forward, **batch 8** | 760 µs |
| full update: 4 epochs × 4 minibatches of 256 | 74.1 ms |

A forward pass on 8 observations through a 50→64→64→4 MLP is ~30k FLOPs. A GPU launch is
~5–10 µs of overhead per kernel plus a host↔device copy in each direction. At batch 8 the GPU
would be **slower than the CPU**, and that path is called 128 times per iteration — 35% of the
compute in the microbenchmark. This is the standard result for CPU-env PPO: cleanrl's own
docs note `ppo.py` is often faster on CPU, and it is why `ppo/config.py` already defaults
`cuda: bool = False` with that reasoning in its docstring.

The update (batch 256, 16 gradient steps per iteration) is the only GPU-friendly piece, and
at 256×64 it is still launch-latency-bound rather than compute-bound. Realistic best case on
a modern GPU: maybe 3–5× on 27% of the compute, minus a slowdown on the rollout. Net: a wash.

### 2.3 What *is* worth 2.2×, measured

Same 102,400-step run, the only change being `SummaryWriter.add_scalar` stubbed out:

| run | wall clock | SPS |
|---|---|---|
| as-is | 96.8 s | 1,058 |
| **TensorBoard scalars disabled** | **43.5 s** | **2,352** |

**55% of wall clock was TensorBoard scalar logging.** GridNav episodes are ~3 steps long, so a
500k-step run logs ~119k episodes × 4 scalars ≈ half a million `add_scalar` calls, each
serialised through the writer's background queue, plus a `flush()` on `episodes.csv` per call
to `log_step_infos`.

**Fixed.** `Logger` now writes episode rows to CSV at full per-episode resolution but emits
TensorBoard scalars as a windowed mean once per iteration, and flushes the CSV every 1000 rows
instead of every call:

| run | wall clock | SPS |
|---|---|---|
| before | 96.8 s | 1,058 |
| **after batching** | **42.2 s** | **2,424** |

**2.29× on the same hardware** — and the ceiling from a perfect GPU was ~1.1×. Nothing
downstream lost resolution: `plot_curves.py` reads the CSV (see its module docstring), and
TensorBoard downsamples past 1000 points anyway. A 100-iteration run now produces 100 chart
points instead of ~12,000, and `check_run.py` still passes. This also matches SB3, whose
`rollout/ep_rew_mean` is already a windowed mean.

### 2.4 The other free lever: more parallel envs

Env stepping is 18% and scales with `num_envs` on a 16-core box (we pin 2 threads and run
`nice`). Going to 16 envs with `AsyncVectorEnv` would raise both the rollout batch (better for
the net) and throughput (better for the env), on hardware that already exists. Note it changes
`batch_size`, so it is a hyperparameter change and the 3-seed runs would need repeating.

---

## 3. When a GPU *would* pay off here

The analysis flips if the network gets big or the batch gets large. Concretely, on this
project's roadmap:

| change | GPU verdict |
|---|---|
| **CNN observations** (`RESULTS_EXPLAINED.md` VII.5) | **Yes.** Convolutions over `(C, H, W)` planes are 100–1000× the FLOPs of this MLP, and the update becomes genuinely compute-bound. |
| **PointMaze** (`PLAN_POINTMAZE.md`) | No. MuJoCo is CPU physics; the policy is still a 64×64 MLP, and `num_minibatches=32` makes minibatches *smaller* (64), which is worse for a GPU. More CPU envs is the right answer. |
| Image-based envs (Atari, MiniGrid RGB) | Yes — that is what cleanrl's `ppo_atari.py` uses a GPU for. |
| Many more envs (128+) and a large batch | Marginal; the update helps, the rollout still does not. |
| PPO-Lagrangian (VII.2) | No — it adds a scalar dual variable, not FLOPs. |

---

## 4. Steps to actually run on a GPU

The good news: **the code is already device-agnostic.** `setup_runtime` returns a device,
`ActorCritic` is `.to(device)`, `RolloutBuffer` allocates on it, and every tensor in
`train.py` is created with `device=device`. Nothing needs porting.

### 4.1 On a machine with a supported GPU (sm_75+, driver matching the torch build)

1. **Verify first**, before changing anything:
   ```bash
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0),
              torch.cuda.get_device_capability(0), torch.version.cuda)"
   ```
   `is_available()` must be `True` and the capability must appear in `torch.cuda.get_arch_list()`.
2. **Stop forcing the lockout.** `Makefile` and `scripts/env.sh` both export
   `CUDA_VISIBLE_DEVICES=""`, which hides every GPU. Make it overridable rather than deleting
   it — it is what keeps runs off a *shared* GPU:
   ```make
   CUDA_VISIBLE_DEVICES ?=          # was: export CUDA_VISIBLE_DEVICES =
   ```
   and pin to one device explicitly when running: `CUDA_VISIBLE_DEVICES=0 make gridnav`.
3. **Turn it on per run:** `python -m ppo.train --config configs/gridnav_v0.yaml --cuda`, or
   set `cuda: true` in the YAML. `Args.cuda` already exists; `setup_runtime` already honours
   `torch.cuda.is_available() and args.cuda`, so a machine without a GPU silently stays on CPU
   rather than crashing.
4. **Determinism.** `torch.backends.cudnn.deterministic` is already set from
   `args.torch_deterministic`. Exact CPU/GPU reproducibility is still not guaranteed —
   floating-point reduction order differs — so do not expect a GPU run to reproduce
   `RESULTS.md` bit for bit. Re-run the CartPole gate (`make cartpole`, ≥450 on ≥2 of 3 seeds)
   as the acceptance test on any new hardware.
5. **Leave the thread pin alone.** Env stepping stays on the CPU; `OMP_NUM_THREADS` still
   matters and still needs to be an environment variable set before torch imports (see the
   `Makefile` header).
6. **Checkpoints stay portable.** `scripts/eval.py` and `scripts/record.py` load with
   `map_location="cpu"`, so a GPU-trained `model.pt` evaluates on CPU without changes.
7. **Measure before believing.** Compare `charts/SPS` against a CPU run of the same config.
   If SPS does not improve, the analysis in §2 was right and the GPU should be given back.

### 4.2 On *this* machine

Not recommended, and only one path exists: install a torch old enough to ship `sm_37` kernels
(around 1.12/1.13 with a cu113 build — check `torch.cuda.get_arch_list()` before trusting any
particular version) into a **separate** venv, never this one. A cu113 build would satisfy the
470 driver, so that blocker does go away — but the ecosystem cost does not: numpy would have
to drop below 2.0 and gymnasium back to 0.29, which removes `AutoresetMode.SAME_STEP` and with
it the correctness guarantees this project is built on. You would be trading a verified
implementation for a card that is slower than the CPU at this size.

**The honest recommendation: stay on CPU, spend the hour on the logging bottleneck in §2.3,
and revisit the GPU question only when the CNN work (VII.5) begins.**
