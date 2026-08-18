# ppo-nav

PPO implemented from scratch, validated on CartPole, then tested on a custom grid
navigation task that ramps up in difficulty (reward tiles, obstacles, hazards, moving goals).

`MD_files/week1/PLAN.md` is the day-by-day plan. This file is the operating manual.

## Quick start

```bash
source scripts/env.sh     # thread pin + CUDA lockout, or just use `make`
make help                 # every target
make test                 # the whole suite
make test-env             # the environment and the gymnasium contract
make test-ppo             # the PPO spec (marked needs_ppo)
python -m ppo.train --config configs/debug.yaml    # smoke run, seconds
```

## Status

**The implementation is complete** (commit `6cdd254`). `ppo/core.py`, `ppo/buffer.py` and
`ppo/train.py` were written against the test suite and are green; the original
`raise NotImplementedError` scaffolding survives as a commented line at the head of each block,
next to the cleanrl line numbers that block maps to. If you are reading this to *re-do* the
exercise, `git checkout 547a633 -- ppo/` restores the skeletons.

| | |
|---|---|
| Written here | `ppo/core.py`, `ppo/buffer.py`, `ppo/train.py` |
| Given as scaffolding | `envs/`, `ppo/config.py`, `ppo/utils.py`, `reference/`, `configs/`, `tests/`, `scripts/` |

The build order was `core.py` → `buffer.py` → `train.py`, driven by the tests:

```bash
pytest tests/test_core.py -q      # networks
pytest tests/test_gae.py -q       # GAE + truncation bootstrapping  <- the hard one
pytest tests/test_buffer.py -q    # storage + minibatching
```

The tests are the specification. They were validated against a known-correct implementation
and mutation-tested: seeding the GAE off-by-one, dropping the truncation bootstrap, sampling
minibatches with replacement, using the wrong policy-head init gain, resampling actions in the
update, and flipping the `explained_variance` sign are each caught by 1–4 tests.

Results live in `MD_files/week1/RESULTS.md` (the numbers) and `MD_files/week1/RESULTS_EXPLAINED.md` (the same numbers from
first principles, plus every bug found and the work left to do).

## Measured reference numbers

Everything below was measured on this machine, CPU-only, 2 threads. Evaluation is
`scripts/eval.py --deterministic`, 500 episodes, seed 0.

**`GridNav-v0`** (5×5, random start/goal, `max_steps = 20`):

| policy | mean return | success | mean length | optimality |
|---|---|---|---|---|
| random | 0.177 ± 0.526 | 34.1% | 16.31 | 0.18 |
| SB3 PPO (oracle) | 0.967 ± 0.015 | 100% | 3.31 | 1.00 |
| **ours, 3 seeds** | **0.967 ± 0.015** | **100%** | **3.31** | **1.000** |
| shortest path (ceiling) | 0.967 | 100% | — | 1.00 |

SB3 reaches the ceiling, so **the environment is definitively learnable** — that separation is
the whole point of running the oracle first, and it is what makes a failure attributable. Our
PPO matches the oracle and the analytic ceiling on every seed.

Down the difficulty ramp (`MD_files/week1/RESULTS.md` §3): 8×8 solves at 0.95–1.00 optimality; a moving goal
is free down to `goal_move_every=2` and needs retraining at 1; **hazards is the one
configuration that is not solved** (≈45% greedy success, negative optimality).

**CartPole-v1**, the gate:

| run | steps | mean episodic return over last 10% |
|---|---|---|
| `reference/ppo_cleanrl_ref.py` (known-good) | 150k | 315 |
| `reference/ppo_cleanrl_ref.py` | 500k | 490 |
| **ours, 3 seeds** | **500k** | **499 / 499 / 499** |

## Read this before you touch anything: three things that will bite you

### 1. `MD_files/week1/PLAN.md`'s CartPole gate is wrong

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

### 3. This PPO deliberately differs from cleanrl in three ways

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

## Logging is where the bugs were

Three of the four defects found in this project were logging bugs, and every one of them was
silent — nothing crashed and no test failed. A missing `charts/episodic_return` made a run
that learned nothing look identical to one that learned; a missing `charts/episodic_cost`
gave the constraint figure nothing to plot; phantom zero-length episode records depressed
every training curve by ~13%. All are fixed, and `tests/test_logging.py` now pins the
contract so a fourth fails loudly instead.

Two of those fixes are worth knowing about because they change what you see:

* **Phantom episodes.** Under `AutoresetMode.SAME_STEP`, gymnasium's vector
  `RecordEpisodeStatistics` emits a second, zeroed record when an episode ends on the step
  right after an autoreset. `Logger` drops `episodic_length == 0` records and prints the
  tally at the end of the run; `plot_curves.py` applies the same filter when reading older
  CSVs, so pre-fix runs plot correctly without being repeated.
* **`EpisodeCostWrapper` is now applied** by `make_env`, so `episode_cost` is an episode
  total rather than the final step's cost. The two only agreed while `hazard_terminates=True`.

Still open (all research, not defects): the hazards config is unsolved and confounds three
variables at once; v0 saturates too fast for ablations; the observation is `2 · size²` so
cross-size transfer is architecturally impossible. See `MD_files/week1/RESULTS_EXPLAINED.md` Parts VI–VII.

## Layout

```
envs/      GridNavEnv + config flags for the whole difficulty ramp, obs adapters
ppo/       the implementation (core, buffer, train) + config/utils scaffolding
reference/ patched cleanrl ppo.py — the known-good baseline and diff target
configs/   YAML per experiment; resolved copy saved into every run dir
tests/     env + gymnasium-contract tests, and the PPO spec (all green)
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
