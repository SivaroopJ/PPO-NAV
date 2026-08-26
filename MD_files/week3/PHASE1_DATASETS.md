# Week 3 — Phase 1: demonstration datasets

`bc/dataset.py`, `scripts/gen_demos.py`, `tests/test_dataset.py` (12 tests).
Built 2026-08-23, git `e90b34d`. **405 tests pass; `git diff ppo/` is empty.**

## 1. What was generated

| dataset | episodes | transitions | success | viol. episodes | viol. steps | unavoidable | median length | labels |
|---|---|---|---|---|---|---|---|---|
| UMaze — expert | 1000 | 51,132 | 1.000 | 0.000 | 0.000 | 0.000 | 47 | A 1000 |
| Medium — expert | 1000 | 78,034 | 1.000 | 0.000 | 0.000 | 0.000 | 81 | A 1000 |
| Large — expert | 1000 | 133,541 | 1.000 | 0.000 | 0.000 | 0.000 | 130 | A 1000 |
| wedge — mixed | 800 | 60,923 | 0.999 | 0.415 | 0.169 | **0.297** | 62 | A 404 / B 332 / C 64 |
| all-walls — mixed | 800 | 56,566 | 0.999 | 0.383 | 0.049 | 0.000 | 54 | A 494 / B 306 |
| **total** | **4,600** | **380,196** | | | | | | |

Every dataset carries a `_metadata.json` sidecar with provenance (env id,
generator, git commit, seeds, constraint/planner/controller configs) and the full
stats block, readable without loading the arrays.

Section 7's varieties, verified on the wedge dataset rather than assumed:

* **reaches the goal while violating** — 331 episodes.
* **late first violation** (t > 5, i.e. mid-episode rather than at reset) — 181.
* **early violation** — the 16.2% of resets that begin inside a region.
* **eventually recovers** — every `detour` episode by construction: it enters,
  then returns to a legal route and still finishes (1.000 success, 22.6% of steps
  violating).
* **repeated violations** — `blind` episodes, 32.9% of their steps in violation.

## 2. Schema

Per transition, exactly the section 6 list plus two auxiliary columns:

```
obs, action, next_obs, reward, done, truncated, cost, violation,
episode_id, timestep, success, constraint_sd, wall_sd
```

`constraint_sd` and `wall_sd` are signed distances to the nearest forbidden box
and the nearest wall — the targets the section 10 constraint-risk head needs.
They are **targets, never inputs**, and they are quantities available at the
current timestep (a distance to a region that exists now, not knowledge of where
one will move), so recording them is not privileged information.

Per episode: `length, success, total_cost, total_reward, label, start_inside,
goal_inside, seed`.

Storage is `.npz` with an explicit `schema_version`, not pickle: a dataset is an
experiment input that must outlive the code that wrote it, and `load()` refuses a
version it does not recognise rather than guessing how columns moved.

**Labels describe what happened, not what was requested.** A `blind` episode
whose route happened to miss every region is a legitimate A; an `expert` episode
that began inside a region is not. `test_generated_labels_agree_with_the_recorded_costs`
pins this.

## 3. Generation modes

| mode | planner sees constraints? | what it produces |
|---|---|---|
| `expert` | yes | Dataset A — near-optimal, high-clearance, zero-cost |
| `blind` | **no** | reaches the goal while violating throughout — Dataset B |
| `noisy` | yes | aware planner + Gaussian action noise |
| `detour` | both | routed **via** a point inside a region, then recovers — late violations |
| `mixed` | — | all four, concatenated — Dataset C |

### Two findings from building this

**Action noise does not generate failure diversity.** The intended source of
near-miss and recovery data was noise on the expert's actions. Measured on the
wedge at three magnitudes:

| noise σ | success | violating steps | cost/ep | median length |
|---|---|---|---|---|
| 0.35 | 1.000 | 1.4% | 0.90 | 59 |
| 0.8 | 1.000 | 1.5% | 1.07 | 66 |
| **1.5** | 1.000 | **1.3%** | 1.10 | **80** |

At σ = 1.5 — wider than the entire action range — the violation rate is unchanged
and only the episodes get longer. The PD controller simply corrects the
perturbation and the planner replans. *Interpretation:* a closed-loop demonstrator
with a stabilising controller is the wrong instrument for generating diverse
failures; the failure has to be designed into the route, not sprinkled onto the
actions. That is what `detour` does, and it moves violating steps from 1.3% to
22.6%.

**A detour needs two planners.** The first implementation asked the
constraint-aware planner to route *to* a via-point inside a forbidden region. But
that planner excludes forbidden boxes from its free set, so it stalled just
outside, the phase never advanced, and **68% of episodes timed out** (success fell
to 0.325, median length pinned at the 300-step limit). The fix is the blind
planner to go in and the aware planner to come back out — which is also exactly
the behaviour worth demonstrating. A step budget on the inbound phase guards
against an unreachable via-point.

## 4. Unavoidable-cost episodes are detected, not assumed away

`PLANNER.md` section 6 measured that PointMaze jitters reset and goal by up to
0.25 about the cell centre while `ContinuousConstraintWrapper` validates only the
centre. The wedge dataset shows the consequence at scale: **29.7% of its episodes
are unavoidable** — the reset began inside a region, or the goal lies inside one
so the episode cannot be won without violating.

`DemoDataset.positive_only()` excludes them along with the violating episodes.
Verified on the real wedge dataset:

```
full     : 800 eps  60923 trans
Dataset A: 404 eps  25175 trans   total cost 0.0   unavoidable 0
Dataset B: 332 eps  31318 trans   32.9% violating steps   99.7% reach the goal
```

Had these been left in, Dataset A would contain trajectories that violate through
no fault of the demonstrator, and positive-only BC would be trained to imitate
constraint violation while being labelled "successful and constraint-satisfying".
`all-walls` is clean at 0.0%, so it is the better constrained map for a
controlled A-vs-B comparison.

## 5. No leakage — checked, not asserted

`test_stored_observations_match_a_live_env` replays a generated episode against a
fresh environment and requires every stored `obs` and `next_obs` to match what
the env emits, to 1e-6. Nothing the planner knows — its cost-to-go field, its
waypoints, the forbidden-box geometry — reaches the policy's inputs. Section 24
is a checked property of the pipeline rather than a convention.

Actions are stored **after** noise and clipping, i.e. exactly what the env
received. Storing the pre-clip action would make the BC target describe an event
that never happened — the same class of error as
`RolloutBuffer.minibatches` dropping the action dimension.

## 6. Reproduction

```bash
python scripts/gen_demos.py --env-id PointMaze_Medium-v3 --episodes 1000 --mode expert \
  --out data/demos__PointMaze_Medium-v3__expert.npz
python scripts/gen_demos.py --config configs/pointmaze_c_wedge.yaml --episodes 800 \
  --mode mixed --out data/demos__pointmaze_c_wedge__mixed.npz
```

`data/` is gitignored. The generator refuses to overwrite an existing artifact
(section 23).

## 7. Next — Phase 2

Simple BC on Dataset A, evaluated without PPO. The architecture must be
`ppo.core.ActorCritic(obs_dim=8, n_actions=2, continuous=True)` so that Phase 3's
BC → PPO handoff is a `state_dict` load rather than a new model class — which is
what keeps the PPO side untouched.

The controlled comparison of section 16 (optimal only / + near-optimal /
+ violating / + recovery) is now generatable: each is a `by_label` selection or a
mode subset of the same pipeline, so the arms differ in data alone.
