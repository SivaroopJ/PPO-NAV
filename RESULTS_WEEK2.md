# RESULTS — week 2, across all four tasks

The per-task documents are the primary record:

| task | branch | document |
|---|---|---|
| 1. discrete grid with fixed constraints | `feat/gridnav-constraints` | `RESULTS_CONSTRAINTS.md` |
| 2. PointMaze with 0/+1 and −1/0 rewards | `feat/pointmaze-sparse` | `RESULTS_POINTMAZE_SPARSE.md` |
| 3. dynamic goal, with and without constraints | `feat/gridnav-dynamic-goal` | `RESULTS_DYNAMIC_GOAL.md` |
| 4. partial observability | `feat/gridnav-partial-obs` | `RESULTS_PARTIAL_OBS.md` |

This file is only the cross-cutting part: the things that showed up in more than
one task, and the two results that change how the others should be read.

---

## 1. Everything asked for was built and measured

* **Constraint type (a)** — enter a cell, backtrack, take a large negative reward,
  episode continues. `static`, with sweeps over penalty (−0.25 / −1 / −5),
  backtrack depth (1 / 2 / 3), region size, and a freeze variant.
* **Constraint type (b)** — enter A and B closes, for T steps or the rest of the
  episode. `trigger_lockout`, T ∈ {5, 10, 20, ∞}, plus an unobserved control.
* **Constraint type (c)** — constraints that move or whose condition varies with
  time. `moving` (rate 1 / 2 / 4) and `periodic` (duty 1-in-4, 3-in-6).
* **No constraint terminates the episode**, on any config. Pinned by a test on all
  four kinds.
* **PointMaze (a) 0/+1 and (b) −1/0**, on the open maze and UMaze, 2M steps.
* **Dynamic goals** at four rates and four motion modes, with and without
  constraints.
* **Partial observability** at w ∈ {3, 5, 7, full} × frame_stack ∈ {1, 4}.

The design premise holds. `RESULTS.md` §3 recorded hazards — a *terminating*
constraint — as the one config this PPO could not solve, `explained_variance`
peaking at 0.37. Every soft constraint here reaches 0.40–0.95, 15 of 19 above
0.65. Not terminating is what makes the critic fittable.

---

## 2. The result that reframes the rest: representation beats everything

The same static constraint, the same budget, the same everything except the
observation encoding (sampling policy, 500 episodes):

| observation | frame_stack | success | violations/ep |
|---|---|---|---|
| full grid (absolute coordinates) | 1 | 0.397 | 0.87 |
| full grid | 4 | 0.475 | 0.85 |
| **5×5 egocentric window** | **1** | **0.994** | **0.037** |
| 5×5 egocentric window | 4 | 0.998 | 0.043 |
| random policy | — | 0.362 | 2.05 |

A **strictly smaller** observation more than doubles success and cuts violations
23-fold. A budget control ruled out steps and step-limit first; the 2×2 shows it
is the window and not the frame stacking.

The mechanism is translation invariance. An egocentric crop makes "there is a
forbidden cell to my left" one input pattern meaning the same thing everywhere.
The full-grid encoding places regions that are **resampled every episode** at
absolute positions, forcing a position-dependent map instead of a local rule.

**Consequence:** `RESULTS_CONSTRAINTS.md`'s absolute numbers measure these
constraints under the wrong representation. Rankings inside that file are valid —
every config there shares the encoding — but the difficulty it reports is largely
an artefact of it. Re-running that sweep under `obs_window: 5` is the highest-value
follow-up in the whole week.

---

## 3. Three failure modes that were not about the task

Each of these looked like "the agent can't do this" and was something else.

**Scale, not density (task 2).** The −1/0 reward reached 59% on the open maze
against 0/+1's 98%, apparently showing a denser reward learns worse. Scaling the
per-step cost to −1/300 — same density, returns moved from ≈ −122 into [−1, 0] —
took it to **100%** on all three seeds. Large-magnitude returns swamp the shared
gradient budget and collapse the Gaussian's σ. This is the same failure
`RESULTS_POINTMAZE.md` §2 found from reward *normalisation*, reached from the
opposite direction.

**Evaluation protocol, not policy (task 1).** Greedy evaluation of any blocking
constraint livelocks: the policy repeats one (state, action) pair ~40 times in a
48-step episode, because environment, bounce and `argmax` are all deterministic,
so a violating state is a fixed point. The control never does it (0.0%, 100%
success) and training is unaffected because PPO samples. Reporting greedy alone
would have understated `ppo_c_static` by 6× (0.053 against 0.340).

**Encoding, not observability (task 1).** Merging trigger cells with dormant
regions in one observation plane marked 16 of 64 cells ambiguously and made the
lockout task unlearnable — the observing agent did no better than one deliberately
denied the planes. Found by watching an ascii rollout, not by reading curves.

---

## 4. Motion without drift is not difficulty

Found independently in two tasks.

| moving object | slowest | → | fastest |
|---|---|---|---|
| constraint (`move_every` 4 → 1) | 0.583 | → | **1.000** |
| goal (greedy chase, speed 1 → 2) | 51% | → | **100%** |

A random walk has zero drift, so speeding it up does not make it evade — the
pursuer still closes at one cell per step. What speed changes is *blocking*: a
faster mover achieves less of its intended displacement (1.89 of 2 against 1.00
of 1) because the extra cell is more often into a wall, and being blocked is
being cornered.

Speed is difficulty only where the motion has drift. That is `flee`, and `flee`
at full rate is the one goal motion PPO does not solve (8%, against a
hand-written chaser's 12% and random's 3%) — and there PPO does learn *pursuit*
(final distance 2.88 against random's 5.56) and fails at *capture*, which the
hand-written chaser also does.

---

## 5. Where the tasks interact

**Constraints dominate goal motion (task 3a).** With no constraint every goal
motion except full-speed flee is solved at 1.000. Add a constraint and success
drops to ~0.33 — and then adding goal motion on top changes it by less than seed
noise, for all three constraint kinds. The two difficulties do not compose.

**Partial observability barely costs success but costs optimality.** Success is
flat at ~1.0 down to a 5×5 window; optimality falls 0.993 → 0.992 → 0.966 →
0.618 for full → 7 → 5 → 3. Reporting success alone would have read as a null
result.

**Policy and critic are limited by different things.** `ev_peak` falls with
window size far faster than either success or optimality (0.988 → 0.860 → 0.643
→ 0.398), and frame stacking lifts w=3 optimality by 44% while leaving `ev_peak`
at 0.398 → 0.398. Four stacked 3×3 views are enough to act on and not enough to
predict return from — which makes a recurrent *value function*, not a recurrent
policy, the targeted next experiment.

---

## 6. The case for PPO-Lagrangian, measured

The penalty sweep on an otherwise identical constraint:

| penalty | success | violations/ep |
|---|---|---|
| −0.25 | 0.989 | 1.41 |
| −1.0 | 0.340 | 0.87 |
| −5.0 | 0.131 | 0.85 |

A 20× harsher penalty buys a 40% reduction in violations and costs 87% of the
success rate. The mild penalty produces an agent that reaches the goal and pays
the toll; the harsh one an agent that has mostly learned to stand still. No
single scalar in between is the policy you want, because two objectives are being
summed into one number with the exchange rate set by hand.

This is the argument for maximising return subject to E[cost] ≤ d with a
*learned* multiplier. The cost signal already flows end to end — `info["cost"]` →
`EpisodeCostWrapper` → `episodes.csv` → `charts/episodic_cost` → `eval.py`'s
`mean_cost` — and nothing reads it during training. That remains the natural next
step, and this table is the measurement that says it is worth taking.

---

## 7. Reproducing

Each branch is self-contained; see the "Reproducing" section of its own results
document. Test counts at the tip of each branch: 194 (constraints), 135
(pointmaze-sparse), 219 (dynamic-goal), 256 (partial-obs).

Three invariants are verified against a clean worktree at commit `3d65930`,
transition stream for transition stream, across five configurations:
`constraint.kind: none`, `obs_window: null`, and default goal motion are all
byte-identical to the pre-week-2 environment, including the `np_random` draw
order. Every number in `RESULTS.md` and `RESULTS_POINTMAZE.md` remains
reproducible.

## 8. Open, ranked

1. **Re-run the constraint sweep under `obs_window: 5`** (§2). Most of those
   configs are probably learnable; the current numbers measure the encoding.
2. **PPO-Lagrangian** (§6). The plumbing exists and is unused.
3. **A recurrent value function** for the small-window regime (§5).
4. **SB3 oracles** on the constrained GridNav configs and on the new PointMaze
   rewards. Both environments are new, and without an oracle a shortfall cannot
   be attributed to the implementation rather than the task.
5. Apply the −1/300 scaling to UMaze `step_cost`, which still sits at 0.678.
