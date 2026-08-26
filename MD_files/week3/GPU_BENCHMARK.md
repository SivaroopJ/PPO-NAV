# Week 3 — GPU / throughput investigation

Answers §26–28 of the Week 3 brief, and research questions **Q15** (is the project
CPU- or GPU-bound?) and **Q16** (would a newer GPU/CUDA environment materially
accelerate experimentation?).

All numbers measured on this machine on **2026-08-23**. This re-runs and extends
`MD_files/GPU_NOTES.md` (2026-08-11), which profiled GridNav only; the continuous
PointMaze workload that Week 3 actually runs on had never been profiled.

**Headline: neither.** The workload is **Python/dispatch-overhead bound**, not
compute bound in either direction — which is why neither a GPU nor more parallel
envs helps. That verdict holds for the current 64×64 MLP and **flips for the CNN
of Architecture Experiment D (§12)**, which is 33–112× the cost and is the one
Week 3 change that would make a GPU worth having.

---

## 1. Machine and software (§28)

```
CPU      Intel Xeon E5-2609 v4 @ 1.70 GHz, 16 cores, 2 NUMA nodes
GPU      2 × Tesla K80 (Kepler, compute capability 3.7), 11441 MiB each
Driver   470.239.06  →  driver CUDA 11.4
nvcc     not installed (no CUDA toolkit on PATH)

python              3.11.15
torch               2.13.0+cu130   (built against CUDA 13.0)
numpy               2.4.6
gymnasium           1.3.0
gymnasium-robotics  1.4.2
mujoco              3.11.0
stable_baselines3   2.9.0

torch.cuda.is_available()  →  False
```

**Both blockers from `GPU_NOTES.md` are unchanged.** The driver (11.4) is far
older than the torch build (13.0), producing the *"NVIDIA driver on your system is
too old (found version 11040)"* warning on every run; and independently, torch
2.13 compiles for `sm_75+` while a K80 is `sm_37`, so even a driver upgrade would
not let this torch launch a kernel on these cards. Nothing has drifted since
2026-08-11 and no action was taken — driver upgrades are sysadmin territory.

---

## 2. Measured throughput (§26)

Full training runs, 2 threads pinned, `CUDA_VISIBLE_DEVICES=""`, `num_envs=8`.

| config | steps | wall | SPS | wall / 1M steps |
|---|---|---|---|---|
| `gridnav_c_static` (discrete) | 102,400 | 58.8 s | **1,740** | **9.5 min** |
| `pointmaze_c_wedge` (continuous, sparse, constrained) | 102,400 | 159.7 s | **641** | **25.9 min** |

PointMaze is **2.7× slower per step** than GridNav. That is the budget Week 3
plans against: a 3-seed 1M-step arm costs ~78 min of wall clock, and the
generalization benchmark of §18 (7 environment families) multiplies it.

---

## 3. Where the time actually goes (§26.2–26.5)

`cProfile` over 20,480 steps of `pointmaze_c_wedge` — 48.2 s profiled
(~15% profiler overhead against the 41.7 s real run).

### 3.1 Fixed startup cost — ~13 s per run

| component | time |
|---|---|
| `zero_cost_path_exists` (constraint-layout validation) | **7.2 s** |
| module imports (torch, mujoco, gymnasium) | 4.5 s |
| `mujoco.from_xml_path` × 8 sub-envs | 1.3 s |

**`zero_cost_path_exists` is called 336 times with identical arguments.** UMaze
has 7 reset and 7 goal locations → 42 distinct pairs, and **each of the 8
sub-envs re-validates all 42 independently** from
`ContinuousConstraintWrapper._validate_layout`. One wrapper construction measures
0.52 s, so ~4–7 s per run is redundant BFS over geometry that is identical across
sub-envs by construction.

*Interpretation, not yet measured as a fix:* this is amortised to irrelevance over
a 26-minute 1M-step run, but it is paid **per run**, and Week 3 generates many
short runs (dataset generation, BC evaluation, 7 environment families × N
constraint configs). Caching validation on the resolved geometry would be a small,
low-risk change. Not made yet — it touches env code and belongs behind a test.

### 3.2 Steady state — ~35 s for 20,480 steps

| component | time | share of steady state |
|---|---|---|
| **all torch math** | **~13.4 s** | **~38%** |
| vector env stepping (`SyncVectorEnv.step`) | 12.1 s | 35% |
| Python glue, GAE, buffer, conversions | ~10 s | 27% |

Within the env-stepping row, the constraint wrapper is **6.4 s of the 12.1 s** —
`signed_distance` (0.55 s self) and `inside_any` (0.48 s self) are pure numpy
called once per env per step, and MuJoCo's own `mj_forward` is only 0.61 s.
**The constraint layer costs more than the physics it constrains.**

The 38% torch share is much higher than GridNav's 9% (`GPU_NOTES.md` §2.1),
because `configs/pointmaze*.yaml` uses `update_epochs: 10 × num_minibatches: 32`
= **320 gradient steps per iteration** at minibatch 64.

**That 38% is not FLOPs.** Broken down:

| torch component | time |
|---|---|
| `run_backward` (autograd engine) | 4.59 s |
| `_single_tensor_adam` (optimizer) | 4.45 s |
| **`_C._nn.linear` (the actual matmuls)** | **1.23 s** |
| `tanh`, `log_prob`, `mul_/sqrt/add_` | ~3.1 s |

Only 1.23 s of 13.4 s is matrix multiplication. The rest is autograd graph
traversal and per-parameter optimizer bookkeeping — **per-op Python and dispatch
overhead, which a GPU does not remove and generally makes worse.**

---

## 4. The decisive microbenchmark: this workload is dispatch-bound

`ActorCritic(obs_dim=6, n_actions=2, continuous=True)`, 2 threads.

| operation | CPU time |
|---|---|
| policy forward, **batch 8** (the rollout batch) | 616 µs |
| policy forward, batch 64 | 736 µs |
| policy forward, batch 256 | 964 µs |
| policy forward, **batch 2048** | 3,162 µs |
| full gradient step @ minibatch 64 | 4,151 µs |
| → 320 gradient steps = one iteration's update | **1,328 ms** |
| → rollout, 256 forwards @ batch 8 | 208 ms |

**Batch 8 → 2048 is 256× the work for 5.1× the time.** A workload whose runtime is
nearly independent of batch size is not compute-bound; it is bound by fixed
per-call cost.

The scale confirms it: the network has **9,413 parameters**, so a forward pass at
batch 64 is **~1.2 MFLOP**. A modern datacentre GPU at ~100 TFLOPS would spend
about **12 nanoseconds** on that arithmetic, against a ~5–10 µs kernel launch plus
two host↔device copies. **The math is roughly three orders of magnitude smaller
than the overhead of dispatching it.**

**Q15 answered — the project is neither CPU-bound nor GPU-bound; it is
Python/dispatch-overhead bound.** Restating the 38% torch share as "38% GPU-able"
would be wrong: less than 4% of steady-state wall clock is arithmetic.

---

## 5. Does vectorization help first? (§27, explicitly asked)

`configs/pointmaze.yaml`, 24,576 steps, batch size held constant at 3,072 so that
the number of gradient steps is identical and only the env/rollout shape changes.

| num_envs | num_steps | wall | SPS |
|---|---|---|---|
| 8 | 384 | 35.8 s | 686 |
| **16** | 192 | **33.8 s** | **727** |
| 32 | 96 | 36.0 s | 683 |

**Flat — a 6% bump at 16 envs, then back down.** *Observed.*

*Interpretation:* `SyncVectorEnv` steps its sub-envs in a serial Python loop, so N
envs × M steps does the same total work regardless of how it is split; the only
structural gain would be the larger rollout forward batch, and §4 just showed
batch size barely moves the clock.

**`AsyncVectorEnv` is architecturally blocked in this project, not merely
untried.** `share_obs_rms()` and `share_count_table()` in `ppo/utils.py` both
assert `SyncVectorEnv` — under `AsyncVectorEnv` each sub-env is a separate
process with its own copy, which silently reintroduces the per-env normalisation
divergence that cost Pendulum −920 vs −213 and collapsed the PointMaze seed spread
from 25.5 to 1.7 (see CLAUDE.md, "Continuous actions"). Multiprocessing here would
trade a verified correctness property for throughput that §4 says is not the
constraint anyway.

**So: no, more envs is not the free lever here.** That answers the §27 instruction
to check vectorization before reaching for better hardware.

---

## 6. Q16 — would a newer GPU/CUDA environment materially help?

**For the current 64×64 MLP: no.** Amdahl's law over §3.2 caps any accelerator at
~1.6× even if all torch time vanished, and §4 says it would not vanish — at batch
8 and batch 64 a GPU is *slower* than this CPU, and the rollout forward is called
256 times per iteration. This reproduces `GPU_NOTES.md`'s conclusion on the
continuous workload it had not previously measured.

**For Architecture Experiment D (§12, CNN map encoder): yes, and this is the real
finding.** A plausible Week 3 encoder — 6 channels (free/occupied, agent, goal,
static forbidden, temporal forbidden, dynamic state), three conv layers, 64-unit
fusion:

| network | params | fwd+bwd @ batch 64 | vs MLP |
|---|---|---|---|
| MLP 6→64→64 (current) | 4,738 | **0.70 ms** | 1× |
| CNN 6×15×15 | 122,914 | **22.89 ms** | **33×** |
| CNN 6×32×32 | 319,522 | **78.67 ms** | **112×** |

*Interpretation, extrapolated from these per-step costs rather than measured
end-to-end:* at PointMaze's 320 gradient steps per iteration and 488 iterations
per 1M steps, the update alone goes from ~0.22 s/iter to **~7.3 s/iter** (15×15)
or **~25 s/iter** (32×32) — roughly **1.2 hours** and **3.4 hours per 1M steps**
against today's 26 minutes. At that point the arithmetic genuinely dominates,
batches are large enough to amortise launch overhead, and a GPU would deliver a
real multiple.

This is exactly the crossover `GPU_NOTES.md` §3 predicted ("CNN observations →
**Yes**"), now with measured numbers attached.

### Practical consequence for Week 3

The K80s cannot run any of this (§1), so **Experiment D as specified is not
affordable on this machine**: a single 3-seed 15×15-CNN arm is ~3.6 hours and a
32×32 arm ~10 hours, before the §18 environment families multiply it.

Options, in the order I would take them:

1. **Do Phases 0–5 (baseline, dataset, BC, BC→PPO, hard negatives) on CPU as
   planned.** None of them change the network, so all of them run at today's
   641 SPS. This is the bulk of the Week 3 brief and it is unblocked.
2. **Shrink Experiment D before scaling it.** A 15×15 encoder at reduced channel
   count and fewer conv layers, on GridNav (1,740 SPS) rather than PointMaze, is
   a legitimate first test of "does spatial weight sharing help?" — §12's actual
   research question — at a fraction of the cost.
3. **Request access to an `sm_75+` machine specifically for Experiment D**, with
   this section as the justification. The ask is narrow and evidence-backed: not
   "RL needs GPUs" but "the CNN arm is 33–112× the MLP and is the one arm that is
   compute-bound."

If a newer GPU does become available, `GPU_NOTES.md` §4.1 already documents the
enable path — the code is device-agnostic, `Args.cuda` exists, and `Makefile` /
`scripts/env.sh` need `CUDA_VISIBLE_DEVICES` made overridable rather than deleted.
**Re-run the CartPole gate (≥450 on ≥2 of 3 seeds) as the hardware acceptance
test**, and expect no bit-for-bit reproduction of Week 1/2 numbers, since
floating-point reduction order differs between CPU and GPU.

---

## 7. Summary

| question | answer |
|---|---|
| Is the implementation using GPU? | **No** — `torch.cuda.is_available()` is False; two independent blockers, both unchanged |
| Which parts are GPU-bound? | **None at current network size.** Only 1.23 s of 13.4 s torch time is matmul; ~4% of wall clock is arithmetic |
| Which parts are CPU-bound? | Env stepping 35% (over half of it the numpy constraint layer, not MuJoCo), Python glue 27% |
| Is env stepping the bottleneck? | Largest single block, but no component dominates — the profile is flat |
| Is NN training the bottleneck? | 38% of steady state, but it is autograd + Adam **overhead**, not FLOPs |
| Is host↔device transfer the bottleneck? | N/A — no device |
| Speedup from GPU? | **~1× today** (Amdahl ceiling ~1.6×, realistically a slowdown at batch 8). **Large for the §12 CNN** |
| Do more parallel envs help? | **No** — 686/727/683 SPS at 8/16/32; SyncVectorEnv is serial, Async is blocked by `share_obs_rms` |
| Newer GPU worth it? | **Not for Phases 0–5. Yes, specifically, for Architecture Experiment D** |

### Findings worth acting on, independent of hardware

* **336 redundant `zero_cost_path_exists` calls per run** (~4–7 s), because 8
  sub-envs each validate the same 42 (reset, goal) pairs. Matters for Week 3's
  many-short-runs workload, not for single long runs.
* **The constraint layer costs more than MuJoCo** — 6.4 s vs 0.61 s of the 12.1 s
  env-stepping block. `signed_distance` and `inside_any` are called once per env
  per step and rebuild numpy temporaries each time; both are vectorizable across
  sub-envs. Untouched so far: it is env code on the measured transition stream,
  and changing it needs the golden-hash check to stay green.

Neither has been changed. Both are recorded here as measured opportunities.

**No PPO code was modified by this investigation.** Every measurement is a
profile, a microbenchmark, or a training run at reduced `total_timesteps`.
