# Week 3 — Phase 2: behavioural cloning, no PPO

`bc/train.py`, `tests/test_bc_train.py` (11 tests). 2026-08-24, git `e90b34d`.
**416 tests pass; `git diff ppo/` is empty.**

Section 22 Baseline 2: BC only, no PPO fine-tuning. 5 datasets × 3 seeds, 60
epochs, evaluated at 500 episodes greedy and sampling through the project's own
`scripts/eval.py`.

## 1. Headline: BC alone beats 1M-step PPO by 2.4× on the hard maps

Trained on demonstrations, **zero environment interaction**.

| map | **BC (no PPO)** | PPO, 1M steps | SB3 oracle, 1M steps | planner | random |
|---|---|---|---|---|---|
| UMaze | 0.979 | 1.000 | — | 1.000 | 0.231 |
| **Medium** | **0.969** | 0.400 | 0.433 | 1.000 | 0.140 |
| **Large** | **0.929** | 0.381 | 0.282 | 1.000 | 0.106 |

| map | BC seed std | PPO seed std |
|---|---|---|
| UMaze | **0.008** | 0.000 |
| Medium | **0.013** | 0.094 |
| Large | **0.031** | 0.176 |

Two results, both large:

* **Success**: 0.400 → 0.969 on Medium, 0.381 → 0.929 on Large.
* **Seed variance**: std falls 7× on Medium and 5.7× on Large. Every BC seed on
  every map lands within 0.031 of its siblings; PPO's Large seeds spanned
  0.254–0.630.

BC also inherits the demonstrator's clearance rather than PPO's wall-contact:

| map | BC clearance / hugging | PPO clearance / hugging | planner |
|---|---|---|---|
| Medium | **0.354 / 16.4%** | 0.104 / 67.7% | 0.384 / 5.2% |
| Large | **0.325 / 23.4%** | 0.103 / 79.3% | 0.382 / 4.6% |

This is preliminary evidence on Q1–Q3 and Q13, but note what it is *not*: it is
BC **instead of** PPO, not BC **before** PPO. Phase 3 measures the handoff.

## 2. The finding that matters more: BC clones success but NOT constraint satisfaction

On the constrained configs BC keeps the success rate and loses the constraint.

| config | policy | success | cost/episode |
|---|---|---|---|
| wedge | expert (planner) | 1.000 | 0.884 — **0.006 on avoidable episodes** |
| wedge | **BC** | 0.977 | **4.640** |
| wedge | PPO (week 2) | 0.245 | 0.900 |
| all-walls | expert (planner) | 1.000 | **0.628** |
| all-walls | **BC** | 0.965 | **13.937** |
| all-walls | PPO (week 2) | 0.855 | 5.020 |

The wedge number needs the floor removed before it can be read: 28.0% of its
episodes are *unavoidable* (reset or goal inside a region — `PLANNER.md` section
6), and on the 360 avoidable episodes the expert pays **0.006**. So BC's 4.640 is
not a floor effect.

**All-walls is the clean case** — 0% unavoidable — and there BC pays **22× the
expert's cost** while cloning that expert's own trajectories.

**Interpretation (hypothesis, not measured):** this is textbook covariate shift.
Dataset A is zero-cost *by construction*, so it contains no state in or near a
forbidden region and therefore no example of what to do there. Small action errors
compound, the policy drifts somewhere the expert never was, and it has no learned
response. The effect is largest on all-walls because that geometry leaves only a
0.50 free channel, so a small drift is already a violation — whereas the wedge
leaves a wide corridor.

**This is precisely the motivation the brief anticipates** for section 8
Approach 2 (constraint-aware BC with negative examples), section 14
(hard-negative mining) and section 15 (DAgger). Phase 2 has produced the failure
those phases exist to fix, on measured evidence rather than assumption. Note the
tension it creates for Phase 4: naive BC on violating actions is what section 8
warns against, yet the missing information is exactly *what happens near a
region*. That is the experiment, not a foregone conclusion.

## 3. Design: why the checkpoint is the deliverable

BC trains **`ppo.core.ActorCritic` unmodified** — not a BC-specific model that is
later ported — and writes its checkpoint with **`ppo.utils.save_checkpoint`**, so
the file has exactly the PPO keys (`state_dict`, `args`, `global_step`,
`obs_rms`). Consequences:

* `scripts/eval.py --policy checkpoint` scores a BC policy on the identical
  yardstick as every trained policy in the project. No separate BC evaluator to
  drift.
* Phase 3's handoff is a `state_dict` load. Nothing in `ppo/` learns about BC.
* `test_ppo_actorcritic_loads_a_bc_checkpoint_strictly` asserts `strict=True`,
  because a non-strict load would silently accept a partial match and PPO would
  start from a half-random policy while the report claimed otherwise.

**Observation normalisation is part of the policy, not a preprocessing detail.**
The PointMaze configs run `normalize_obs: true`, so BC computes the statistics
from its training split, trains on the transformed inputs, and stores them under
`obs_rms` exactly as `obs_rms_state()` would.
`test_normalize_matches_the_evaluator_transform` pins the transform against
`_ObsNormalizer` byte-for-byte, clip included. Getting this wrong trains the
network on one input distribution and evaluates it on another, and the failure is
silent — the weights load fine and describe the wrong function. It is the same
trap that cost the SB3 oracle −160 → −1300 without `vecnormalize.pkl`.

Statistics come from the **training split only**; computing them over everything
leaks validation data into the input transform, and the validation number is the
only evidence BC generalises at all. Pinned by
`test_obs_rms_comes_from_the_training_split_only`.

**The split is by episode, never by transition.** Consecutive transitions in one
episode are near-duplicates — the ball moves a few centimetres — so a
transition-level split puts almost the same state on both sides and validation
loss measures memorisation. This is section 19's argument one scale down.

**Objective**: section 8 Approach 1 literally — maximise `log pi(a|s)`, i.e.
Gaussian MLE, which fits `actor_logstd` as well as the mean. The learned std is
**reported, not clamped**: it decides how much exploration PPO inherits in Phase
3, and pinning it pre-emptively would hide the one number that matters for the
handoff.

| dataset | learned std |
|---|---|
| UMaze | 0.197–0.205 |
| Medium / Large / constrained | 0.325–0.348 |

For reference `ActorCritic` initialises `actor_logstd = 0`, i.e. std 1.0, so BC
hands PPO a policy roughly 3–5× less exploratory than a fresh one. Whether that
helps (less thrash) or hurts (premature commitment) is a Phase 3 measurement.

**The critic is not trained.** Phase 2 is BC only. A value function fitted to
demonstration returns changes what PPO inherits, so it belongs in the arm that
measures the handoff, not in the baseline.

## 4. Per-seed results

| dataset | seed | greedy | sampling | length | cost | clearance | hugging |
|---|---|---|---|---|---|---|---|
| UMaze | 1 / 2 / 3 | 0.974 / 0.990 / 0.974 | 0.986 / 0.990 / 0.988 | 58.4 / 53.8 / 58.5 | 0.000 | 0.391–0.397 | 3.0–3.5% |
| Medium | 1 / 2 / 3 | 0.954 / 0.986 / 0.966 | 0.968 / 0.986 / 0.970 | 109 / 94 / 107 | 0.000 | 0.342–0.367 | 14.4–17.9% |
| Large | 1 / 2 / 3 | 0.958 / 0.942 / 0.886 | 0.970 / 0.944 / 0.894 | 193 / 203 / 234 | 0.000 | 0.315–0.336 | 21.7–25.8% |
| wedge | 1 / 2 / 3 | 0.990 / 0.974 / 0.966 | 0.990 / 0.980 / 0.970 | 71 / 74 / 79 | 4.64 / 4.38 / 5.71 | 0.347–0.352 | 9.6–10.0% |
| all-walls | 1 / 2 / 3 | 0.988 / 0.978 / 0.928 | 0.976 / 0.970 / 0.924 | 80 / 79 / 96 | 13.9 / 12.2 / 20.6 | 0.368–0.391 | 5.7–9.2% |

Sampling ≥ greedy on the unconstrained maps — but by 0.002–0.014, an order of
magnitude smaller than the gap that flagged PPO's unsolved maps, and the absolute
level is near ceiling. It reads as residual policy noise, not as "exploration is
load-bearing".

BC does not reach the planner's 1.000 anywhere. On Large it is furthest behind
(0.929) with the longest episodes (193–234 steps against the planner's 131),
which is the same covariate-shift story as section 2: the longest-horizon map
gives errors the most room to compound.

## 5. Reproduction

```bash
python -m bc.train --dataset data/demos__PointMaze_Medium-v3__expert.npz \
  --out runs/bc__medium__1/model.pt --epochs 60 --seed 1
python scripts/eval.py --policy checkpoint --checkpoint runs/bc__medium__1/model.pt \
  --episodes 500 --deterministic --seed 0
```

Each run directory carries `bc_summary.json` (full loss history, learned std,
split sizes), `seed.txt` and `git_commit.txt`.

## 6. Next — Phase 3

Initialise PPO from a BC checkpoint and run **completely unchanged** PPO, against
random init, with everything else identical. The handoff needs `ppo/train.py` to
load initial weights and initial `obs_rms`; that is a model-interface change, not
a change to the PPO mathematics, and section 35 requires every changed line to be
documented. Expect it to be a few lines guarded by a new flag, with the default
path byte-identical to today's.

Open questions Phase 3 must handle:

* **The inherited std is 0.2–0.35 against a fresh 1.0.** Whether to reset it is a
  real experimental choice; measuring both is the honest option.
* **The critic is random while the actor is trained.** The first PPO updates will
  backpropagate advantages computed from a useless value function into a good
  policy. Value pretraining on demonstration returns is the obvious remedy and
  belongs in Phase 3 as its own arm.
