# Week 3 — the geometric demonstrator

`envs/planner.py` + `tests/test_planner.py` (12 tests). Built 2026-08-23,
git `e90b34d`. **No file under `ppo/` was modified**; the PPO algorithm is
untouched, as Week 3 section 2 requires.

## 1. Why it exists

Phase 1 needs demonstrations. The intended source — the SB3 oracle — was measured
in `PHASE0_BASELINE.md` section 7 and rejected: 0.433 success on Medium, 0.282 on
Large. Most of its trajectories are failures, and the successful remainder is
biased toward easy (reset, goal) pairs. A demonstrator that merely matches the
PPO baseline teaches PPO nothing.

This is the continuous analogue of GridNav's BFS oracle (`info["shortest_path"]`):
it plans on geometry instead of learning from reward, so it is near-optimal by
construction, constraint-aware by construction, and works on maps it has never
seen — which section 18's random map families will require.

## 2. Result

200 episodes per map, greedy, measured through the same clearance instrumentation
`scripts/eval.py` uses.

| map | **planner** | our PPO | SB3 oracle | random |
|---|---|---|---|---|
| UMaze | **1.000** | 1.000 | — | 0.231 |
| Open | **1.000** | 0.989 | — | 0.182 |
| **Medium** | **1.000** | 0.400 | 0.433 | 0.140 |
| **Large** | **1.000** | 0.381 | 0.282 | 0.106 |

| map | length | median clearance | wall-hugging |
|---|---|---|---|
| UMaze | 50.7 | 0.392 | 2.4% |
| Open | 44.6 | 0.728 | 0.0% |
| Medium | 78.0 | 0.384 | 5.2% |
| Large | 130.9 | 0.382 | 4.6% |

On UMaze it matches trained PPO on length (50.7 vs 49.6) while carrying more
clearance (0.392 vs 0.317). On Medium and Large it solves what neither PPO
implementation could.

Planning throughput is ~0.2 s/episode including the Dijkstra, and cost-to-go
fields cache per goal, so a 10k-episode dataset is roughly half an hour.

## 3. Design

**A cost-to-go field, not a per-episode path.** Dijkstra runs once per
(goal, forbidden geometry) and the path from any start is steepest descent on the
field. This mirrors `grid_nav.py::_dist_field`, which caches on
`(goal, blocker mask)` for the same reason — both fully determine the field, so a
hit cannot be stale. It matters because reset positions are continuous and
jittered; a per-episode search would repeat thousands of times.

**Clearance is in the objective, not just the feasibility test.** Edge cost is
`step_length * (1 + clearance_weight * shortfall)`, where shortfall rises from 0
to 1 as clearance falls from `prefer_clearance` (0.35) to the ball radius (0.10).
A plain shortest path cuts corners and grazes; this drives down corridor centres
and accepts a tight passage only when there is no alternative.
`test_clearance_weight_actually_buys_clearance` pins it.

**Pure-pursuit + velocity PD control.** PointMaze's action is a force on a damped
double integrator (probed: a unit action adds ~0.238 to velocity per step), so
tracking needs a velocity controller. Gains were tuned over a grid at 20 episodes
× 3 maps; `speed = 10.0` is the knee. Below it demonstrations are needlessly long
(speed 3.5 → 138 steps on UMaze against 52); above it length barely improves while
contact rises, because the action saturates at the ±1 clip and the controller
degrades toward bang-bang (speed 14 buys 3 steps on UMaze and triples hugging on
Large, 3.9% → 9.0%).

**No information leaks into the policy.** The planner reads the maze layout, which
section 24 permits — the env is fully observable and the layout is available at
the current timestep. What must not happen is the planner's *output* entering the
agent's observation. It does not: this module emits (observation, action) pairs,
and the observation recorded is exactly the one the env emits.

## 4. Constraint awareness

20 episodes on UMaze under two Week 2 geometries, comparing a planner given the
forbidden boxes against one denied them.

| geometry | planner | success | cost/episode | length |
|---|---|---|---|---|
| wedge | **constraint-aware** | 1.000 | **0.000** | 55.1 |
| wedge | constraint-blind | 1.000 | 8.150 | 45.5 |
| all-walls | **constraint-aware** | 1.000 | **0.650** | 49.1 |
| all-walls | constraint-blind | 1.000 | 4.150 | 45.5 |

For reference, Week 2's best *trained* policy on the wedge scored 0.245 success at
0.9 cost, and on all-walls 0.855 success at 5.02 cost.

## 5. Two bugs worth recording

Both are pinned by named tests, because both failed silently.

**The flat observation layout is not the intuitive one.** `adapt_observations`
uses gymnasium's `flatten`, which walks a Dict space in **sorted key order** —
`achieved_goal, desired_goal, observation` — giving 8 dimensions:

```
obs[0:2]  achieved_goal    the agent's (x, y)
obs[2:4]  desired_goal     the goal's (x, y)
obs[4:6]  observation[:2]  (x, y) again, duplicated
obs[6:8]  observation[2:]  (vx, vy)
```

Assuming `[x, y, vx, vy, gx, gy]` makes obs[4:6] read as the goal when it is
really the position, so the controller believes it has already arrived and
commands nothing. **No exception is raised — the episode simply times out.** It
cost a 10-minute timeout before the symptom (`pos == goal` in every row) was
noticed. Pinned by `test_flat_observation_layout_is_as_assumed`.

**Forbidden boxes must enter the clearance preference, not only feasibility.**
They were excluded from the free set but not from the cost, so paths ran flush
along a forbidden boundary. Every waypoint was legal — 0 of 1420 inside — and the
tracked trajectory still cost 6.5 per episode, because p95 tracking error is 0.15
and the path left no margin. Separating `wall_clearance` (hard, gates
feasibility) from `clearance` (soft, enters the cost) took wedge cost 6.5 → 0.000.
Pinned by `test_forbidden_boxes_enter_the_clearance_preference`.

## 6. A latent gap in Week 2's constraint validation

Found while debugging the above, and it changes how some Week 2 numbers read.

`ContinuousConstraintWrapper._validate_layout` rejects a layout whose reset or
goal **cell centre** lies inside a forbidden box, with an explicit rationale: a
goal inside a region "would force a violation to succeed", making "did it learn to
avoid?" unanswerable. But PointMaze jitters both reset and goal by up to
`position_noise_range = 0.25` about that centre (`maze_v4.py:257`, measured max
offset 0.250), and the check only sees the centre.

Measured over 400 resets per config:

| config | resets starting **inside** | goals **inside** |
|---|---|---|
| `pointmaze_c_wedge` | **16.2%** | **12.2%** |
| `pointmaze_c_hotspot` | 3.2% | 3.5% |
| `pointmaze_g_allwalls` | **0.0%** | **0.0%** |

On the wedge — Week 2's headline failure case — the wedge box edge sits 0.15 from
the reset cell centre while the noise reaches 0.25. So roughly one episode in six
begins already violating, and one goal in eight cannot be reached without
violating. **There is a floor of unavoidable cost on that config that no policy
can beat**, which is precisely the experimental-hygiene condition the validation
was written to enforce.

**This does not overturn Week 2's conclusions.** The wedge's 90.9% wall-hugging is
far larger than a 16% floor explains, and `all-walls` — the geometry carrying
Week 2's headline positive result — is completely clean at 0.0%/0.0%. What it does
mean is that **wedge cost-per-episode figures should not be read as purely learned
behaviour**, and that Dataset A must exclude unavoidable-cost episodes rather than
assume validation caught them.

`envs/continuous_constraints.py` was deliberately **not** changed: tightening the
check would alter the measured transition stream and break Week 2 reproducibility.
It is recorded here and handled in the dataset generator instead.

## 7. What this settles, and what it does not

`PHASE0_BASELINE.md` section 7.2 left open whether the 0.103 median clearance
shared by every unsolved policy was **structural** (forced by corridor geometry) or
a **property of what those policies learned**. The oracle could not answer it,
because the oracle also fails.

**Settled: it is not structural.** The planner solves Medium and Large on the same
geometry at 0.384 and 0.382 clearance with under 6% hugging. A policy achieving
0.38 where PPO and SB3 both sit at 0.103 proves the maze does not force contact.

**Still open: causation.** The planner keeps clearance *by construction* — it is in
the objective — so it cannot show that hugging *causes* failure rather than
accompanying it. Distinguishing those needs a *learned* policy that solves these
maps, which is exactly what Phase 3 (BC → PPO) is meant to produce. The question
is now a Week 3 deliverable rather than an unanswered aside.

## 8. Next

Phase 1: the dataset generator. The planner supplies Dataset A directly. Dataset B
(violating) comes from running the constraint-**blind** planner against a
constrained env — already demonstrated in section 4, where it produces successful
trajectories carrying 8.15 cost per episode, which is exactly "reaches the goal but
violates along the way". Recovery trajectories come from starting inside a region
and planning out.

Episodes whose reset or goal lands inside a forbidden region (section 6) must be
detected per-episode and routed to Dataset B/C rather than silently included in A.
