# ppo-nav

PPO implemented from scratch, validated on CartPole, then tested on a custom grid
navigation task that ramps up in difficulty (reward tiles, obstacles, hazards, moving goals).

`PLAN.md` is the day-by-day plan. This file is the operating manual.

## Quick start

```bash
source scripts/env.sh     # thread pin + CUDA lockout, or just use `make`
make help                 # every target
make test-env             # 38 tests: the environment and the gymnasium contract
make test-ppo             # 37 tests: the spec for the code you are writing (red)
```

## What is done and what is yours

| | |
|---|---|
| **Yours** | `ppo/core.py`, `ppo/buffer.py`, `ppo/train.py` — commented skeletons with signatures, docstrings, and the exact cleanrl line numbers each block maps to |
| Given | `envs/`, `ppo/config.py`, `ppo/utils.py`, `reference/`, `configs/`, `tests/`, `scripts/` |

Work in the order `core.py` → `buffer.py` → `train.py`, driven by the tests:

```bash
pytest tests/test_core.py -q      # networks
pytest tests/test_gae.py -q       # GAE + truncation bootstrapping  <- the hard one
pytest tests/test_buffer.py -q    # storage + minibatching
python -m ppo.train --config configs/debug.yaml    # runs in seconds
```

The tests are the specification. They were validated against a known-correct implementation
(all 75 pass) and mutation-tested: seeding the GAE off-by-one, dropping the truncation
bootstrap, sampling minibatches with replacement, using the wrong policy-head init gain,
resampling actions in the update, and flipping the `explained_variance` sign are each caught
by 1–4 tests.

## Measured reference numbers

Everything below was measured on this machine, CPU-only, 2 threads.

**`GridNav-v0`** (5×5, random start/goal, `max_steps = 20`):

| policy | mean return | success | mean length | optimality |
|---|---|---|---|---|
| random | 0.177 ± 0.526 | 34.1% | 16.31 | 0.18 |
| **SB3 PPO @200k** | **0.967 ± 0.015** | **100%** | **3.31** | **1.00** |
| shortest path (ceiling) | 0.967 | 100% | — | 1.00 |

SB3 reaches the ceiling, so **the environment is definitively learnable**. If your PPO fails
here, the bug is in your PPO. That separation is the whole point of running the oracle first.

**CartPole-v1**, the gate (`reference/ppo_cleanrl_ref.py`, known-good):

| steps | mean episodic return over last 10% |
|---|---|
| 150k | 315 |
| **500k** | **490** |

## Read this before you start: three things that will bite you

### 1. `PLAN.md`'s CartPole gate is wrong

It says "~500 in ≤150k steps". **Not reachable with these hyperparameters** — the known-good
reference scores ~315 at 150k, and an independent SB3 run agrees (402 ± 104 final-eval).
`anneal_lr` drives the LR to zero across whatever budget you give it, so a short run spends
most of its life at a near-zero learning rate.

**Use `configs/cartpole.yaml` (500k, threshold 450).** `make ref-fast` exists for quick
iteration, but a correct implementation scores ~315 there — do not mistake that for failure.

### 2. cleanrl's PPO is subtly broken on this machine's gymnasium

The venv has **gymnasium 1.3.0**; cleanrl pins **0.29.1**. Two breaking changes:

* Its episode-logging block never fires, so runs log **no `charts/episodic_return` at all** —
  silently. Losses and SPS still appear, so the run looks fine.
* gymnasium 1.0 changed the default vector autoreset to `NEXT_STEP`, which injects a fake
  transition (terminal obs, reward 0, `terminated=False`) after every episode. cleanrl trains
  on it. On GridNav that is 5% of all data, and it teaches the critic `V(goal) ≈ γ·V(start)`
  instead of ~0.

`reference/ppo_cleanrl_ref.py` is the patched, verified copy — use it as your diff target, not
`~/projects/cleanrl/cleanrl/ppo.py`. Full explanation in `reference/README.md`.

### 3. Your PPO deliberately differs from cleanrl in three ways

When you diff, these are **expected**:

1. `AutoresetMode.SAME_STEP` is passed to `SyncVectorEnv` (`ppo/utils.py`).
2. **Truncation is bootstrapped.** cleanrl treats a time-limit cutoff as if the world ended.
   Fine on CartPole, wrong on GridNav where truncation is the *common* ending. SB3 bootstraps
   too, which is what makes it a fair oracle.
3. Episode logging reads the vector wrapper's `infos["episode"]`.

## Debugging checklist

Losses in RL are meaningless — policy loss goes to ~0 whether you are learning or not. In order:

1. **`charts/episodic_return`** — is it rising? Only this matters.
2. **`losses/explained_variance`** — should climb toward 1. Near 0 or negative means your critic
   is useless and your advantages are noise. Almost always a GAE/returns bug → `pytest tests/test_gae.py`.
3. **`losses/approx_kl`** — should sit around 0.01–0.03. Above ~0.1 means updates are too aggressive.
4. **`losses/clipfrac`** — roughly 0.05–0.3. ~0 means updates do nothing; ~1 means far too big.
5. **`losses/entropy`** — should fall slowly. Collapsing in the first few thousand steps usually
   means the entropy sign is flipped (it is a *bonus*, so it is subtracted from the loss).
6. **Beat random.** 0.177 on GridNav. Measure, do not assume.
7. **`terminated` and `truncated` are different things.**
8. **Run 3 seeds.** A single seed tells you nothing.

Watch a policy directly — usually faster than reading charts:

```bash
make watch CKPT='runs/GridNav-v0__ppo__1__*/model.pt'    # ascii, zero deps
```

## Layout

```
envs/      GridNavEnv + config flags for the whole difficulty ramp, obs adapters
ppo/       your implementation (core, buffer, train) + given config/utils
reference/ patched cleanrl ppo.py — the known-good baseline and diff target
configs/   YAML per experiment; resolved copy saved into every run dir
tests/     env + gymnasium-contract tests (green), PPO spec (red until you write it)
scripts/   eval, train_sb3, plot_curves, record, check_run
runs/      tensorboard + episodes.csv + updates.csv + config.yaml + model.pt
figures/   deliverables (tracked in git; runs/ and videos/ are not)
```

## Environment

Python 3.11 venv at `~/venvs/ppo-nav`, symlinked as `.venv`. gymnasium 1.3.0, torch 2.13.0,
SB3 2.9.0, numpy 2.4.6.

**CPU only.** `torch.cuda.is_available()` is `False` — the Tesla K80s report driver CUDA 11.4
against a `cu130` torch build. This costs nothing: a 64×64 MLP is faster on CPU, and env
stepping dominates anyway. The `Makefile` pins 2 threads and exports `CUDA_VISIBLE_DEVICES=""`,
which also keeps you off a shared GPU.
