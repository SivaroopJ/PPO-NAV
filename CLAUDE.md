# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

PPO implemented from scratch (`ppo/`), validated against a known-good reference on CartPole,
then run against a custom grid-navigation env (`envs/`) over a difficulty ramp. The whole
design rests on one strategy: **never debug a new algorithm and a new environment at the same
time.** The algorithm is verified against `reference/ppo_cleanrl_ref.py` on CartPole; the env
is verified against the SB3 PPO oracle. Only then are they combined.

`PLAN.md` is the (amended) day-by-day plan, `README.md` the operating manual, `RESULTS.md` the
measured numbers, `RESULTS_EXPLAINED.md` a long-form walkthrough. Note that `README.md`'s
"what is yours" section is stale: `ppo/core.py`, `ppo/buffer.py` and `ppo/train.py` are
implemented as of commit `6cdd254` (the old `NotImplementedError` scaffolding lines survive
commented out, one per step, alongside the cleanrl line numbers each block maps to).

## Environment and commands

Python 3.11 venv at `~/venvs/ppo-nav`, symlinked as `.venv`. **CPU only** — `torch.cuda.is_available()`
is False (Tesla K80 + driver CUDA 11.4 against a `cu130` torch build). Do not add GPU code paths.

Always go through `make`, or `source scripts/env.sh` for an interactive shell. Both export the
2-thread pin and `CUDA_VISIBLE_DEVICES=""`. These *must* be environment variables — OpenMP reads
`OMP_NUM_THREADS` at torch import time, so `torch.set_num_threads()` is already too late.

```bash
make help                # every target
make test                # all 75 tests
make test-env            # env + gymnasium-contract tests only
make test-ppo            # tests marked needs_ppo (the algorithm spec)
make setup               # editable install into the external venv (the one mutating step)

.venv/bin/python -m pytest tests/test_gae.py -q                       # one file
.venv/bin/python -m pytest tests/test_gae.py -q -k truncation         # one test
.venv/bin/python -m ppo.train --config configs/debug.yaml             # seconds-long smoke run

make ref / make check-ref    # known-good cleanrl baseline on CartPole + its assertion
make cartpole / make gridnav / make sb3 / make baseline
make plot / make record CKPT=... / make watch CKPT=... / make tb
```

`make check-ref` and `scripts/check_run.py` exist because a run can produce a full-looking
TensorBoard and contain nothing. Run `check_run.py --require <tag>` after any change to logging
or any `gymnasium` upgrade.

## Architecture

**Config layering** (`ppo/config.py`): the tyro dataclass `Args` is the schema (mirrors cleanrl's
`Args` field for field so the line-by-line diff survives), YAML in `configs/` supplies defaults,
CLI overrides YAML. Unknown YAML keys raise rather than being ignored. `finalize()` derives
`batch_size`/`minibatch_size`/`num_iterations` and enforces consistency. The fully resolved
config is written to every run dir, so `runs/*/config.yaml` is a self-describing experiment log.
Nested env flags are exposed as `--env.size`, `--env.shaping`, …

**`ppo/`**: `core.py` (`ActorCritic`, `layer_init`, `explained_variance`) → `buffer.py`
(`compute_gae` as a free function, `RolloutBuffer` wrapping it) → `train.py` (the loop).
`compute_gae` is deliberately split out from the loop so it is unit-testable in isolation —
that split is the main structural divergence from cleanrl's single file.

**`envs/`**: `grid_nav.py` holds `GridNavEnv` + `GridNavConfig`, where the *entire* difficulty
ramp (walls, hazards, reward tiles, moving goal, size) is config flags and extra observation
planes, so adding difficulty is a YAML change, not a code change. `adapters.py` keeps
`ppo/train.py` from ever importing `envs` — training goes through `gym.make(env_id)` and
`adapt_observations`, so the PPO works on any discrete-action gymnasium env.

**Logging** (`ppo/utils.py::Logger`): TensorBoard tag names are byte-identical to cleanrl's so
reference and own runs overlay. The CSVs (`episodes.csv`, `updates.csv`) are the canonical
source for `scripts/plot_curves.py`, because `EventAccumulator` silently downsamples past 1000
points. Episode cost is logged separately from reward — that separation is the on-ramp to
constrained RL (PPO-Lagrangian), so do not fold cost into the reward.

## Non-obvious invariants — most bugs here have been one of these

* **The venv has gymnasium 1.3.0; cleanrl pins 0.29.1.** Two breaking vector-API changes drove
  four separate silent failures. Read `reference/README.md` before touching anything vector-related.
* **`AutoresetMode.SAME_STEP` must be passed to `SyncVectorEnv`** (`ppo/utils.py::make_vector_env`).
  Gymnasium 1.0's `NEXT_STEP` default injects a transition that never happened after every episode
  — 5% of GridNav data, and it teaches the critic `V(goal) ≈ γ·V(start)` instead of ~0.
  `tests/test_vector_api.py` pins this contract.
* **The final observation key is `infos["final_obs"]`** (with an `infos["_final_obs"]` mask), not
  `info["final_observation"]`, and it exists only under `SAME_STEP`.
* **Truncation is bootstrapped** (`bootstrap_on_truncation=True`), folded into the reward as
  `rewards[t, i] += gamma * V(final_obs[i])` so the generic GAE loop needs no special case.
  cleanrl does *not* do this — that divergence is deliberate; do not "fix" it back when diffing.
  A genuine *termination* must leave the reward untouched (`tests/test_gae.py` Case G).
* **Do not add features to `reference/ppo_cleanrl_ref.py`.** It is upstream `fe8d8a0` plus
  exactly three marked `PATCH(gym1.3)` hunks (`gym13.patch` is the audit trail); its value is
  that everything else is byte-identical. Change `ppo/` instead. Never modify `~/projects/cleanrl`.
* **CartPole's gate is 500k steps / ≥450**, not PLAN.md's original "500 in ≤150k" — that is
  unreachable with these hyperparameters (`anneal_lr` spends a short run at near-zero LR). A
  correct implementation scores ~315 at 150k; do not mistake that for failure.
* **The tests are the specification.** They were validated against a known-correct implementation
  and mutation-tested (GAE off-by-one, dropped truncation bootstrap, minibatching with
  replacement, wrong policy-head init gain, resampled actions in the update, flipped
  `explained_variance` sign are each caught). Treat a red test as the code being wrong.
* Row 0 is the **top** row; `MOVES[0]` is up. Moving into a wall is a **no-op**, not a slide.
* Truncation lives inside `GridNavEnv`, not a `TimeLimit` wrapper, because `max_steps = 4*size`
  and `size` is a runtime kwarg. `envs/__init__.py` registers with `max_episode_steps=None`.
* All env randomness goes through `self.np_random`, never global `np.random`.

## Judging a run

Losses in RL are meaningless — policy loss goes to ~0 whether or not learning is happening.
In order: `charts/episodic_return` rising; `losses/explained_variance` climbing toward 1 (near
0 means the critic is useless, almost always a GAE/returns bug); `approx_kl` ≈ 0.01–0.03;
`clipfrac` ≈ 0.05–0.3; entropy falling slowly. Beat random (0.177 on GridNav-v0) — measure, do
not assume. Always run 3 seeds. `make watch CKPT=...` renders an ascii rollout and is usually
faster than reading charts.

## Known open issues (see RESULTS.md §5–6)

* Observation dim is `2 * size**2`, so a 5×5 checkpoint cannot load into an 8×8 env at all.
  Cross-size transfer needs a size-agnostic observation (CNN or relative coordinates).
* The hazards config is the one config this PPO does not solve (~45% greedy success, negative
  optimality, `explained_variance` peaking at 0.37). It also confounds three variables at once
  (size, walls, hazards), so its underperformance is not attributable yet.
* v0 saturates by ~50k of 500k steps, which is why the GAE ablation was a null result.
  Ablations belong on hazards.
* **Performance (fixed):** ~55% of training wall clock used to be TensorBoard scalar logging.
  `Logger` now writes episodes to CSV at full resolution but emits TensorBoard scalars as a
  windowed mean once per iteration — 102,400 steps went 96.8 s → 42.2 s (2.29×). Keep it that
  way: one `add_scalar` per episode is the trap, because GridNav episodes are ~3 steps long.

Two issues previously listed here are **fixed**: phantom zero-length episode records
(`ppo/utils.py` + `plot_curves.py`, all figures regenerated) and the unapplied
`EpisodeCostWrapper` (now wired into `make_env`). Both are pinned by `tests/test_logging.py`.

## Other documents

* `PLAN_POINTMAZE.md` — staged plan for continuous actions and the PointMaze benchmark,
  with verified `gymnasium-robotics` 1.4.2 facts (note: the *unsuffixed* `PointMaze_*-v3` ids
  are the **sparse** ones, and `continuing_task=True` means episodes never terminate).
* `RESULTS_POINTMAZE.md` — the execution of that plan. Continuous PPO works; ours matches the
  SB3 oracle on PointMaze. Read §4 before quoting any PointMaze return: dense reward plus
  `continuing_task=False` makes **return a perverse objective** — reaching the goal ends the
  episode and forfeits the rest, so both agents learn to loiter near it instead.

## Continuous actions

`ActorCritic(..., continuous=True)` swaps `Categorical` for `Normal` with a state-independent
`actor_logstd` parameter; the discrete path is untouched and GridNav stays reproducible.
Three traps, all of which bit during implementation and all now covered by
`tests/test_core_continuous.py`:

* **`RolloutBuffer.minibatches` must keep the action dimension.** `actions.reshape(-1)` is
  right for `Discrete` and silently wrong for `Box` — on `act_dim=1` it merely drops the
  trailing 1, `log_prob` then broadcasts `(B,1)` against `(B,)` to `(B,B)`, and you get a
  finite loss with `approx_kl` ≈ 90 and `clipfrac` pinned at 1.0. The invariant to test is
  that `exp(new_logp − old_logp)` is exactly 1 before any gradient step.
* **Never clip the action before storing it.** The env clips; storing the clipped action makes
  the stored log-prob describe a different event and the ratio meaningless.
* **Normalisation statistics must be SHARED across sub-envs.** gymnasium's
  `NormalizeObservation`/`NormalizeReward` are per-env wrappers, so N parallel envs keep N
  disagreeing estimates; SB3's `VecNormalize` keeps one. On the reward side this cost Pendulum
  −920 vs −213, and `normalize_reward` is now off for that measured reason. On the observation
  side `share_obs_rms()` (called from `make_vector_env`) hands every sub-env the same
  `RunningMeanStd`: Pendulum −210.7 → −175.4, PointMaze return 92.9 → 104.8, and the PointMaze
  seed spread collapsed from 25.5 to **1.7**. Do not reach for
  `gym.wrappers.vector.NormalizeObservation` — it asserts `NEXT_STEP` autoreset, which this
  project cannot use. `share_obs_rms` asserts `SyncVectorEnv`, because `AsyncVectorEnv` would
  give each process its own copy and silently reintroduce the bug.
* `normalize_obs` is mandatory for continuous control and must stay **off** for GridNav, whose
  observations are already one-hot in [0, 1] — turning it on makes `RESULTS.md` irreproducible.

Observation statistics are saved into the checkpoint (`obs_rms`, a single shared dict; older
checkpoints hold a per-env list and both are still read) and replayed frozen at evaluation.
`scripts/eval.py` does the same for SB3's `vecnormalize.pkl` — without it the oracle is fed raw
observations and scores −1300 instead of −160, which makes it worthless as an oracle. A
handicapped oracle is worse than no oracle: it confirms whatever you already believe.
* `GPU_NOTES.md` — why this workload stays on CPU (the K80s are unusable *and* the tensor math
  is ~9% of wall clock), plus the exact steps to enable CUDA on hardware where it makes sense.

## Conventions

Run dirs are `runs/<env_id>__<exp_name>__<seed>__<unix_ts>/`. `runs/` and `videos/` are
gitignored; `figures/` is tracked. Do not commit unless asked.
