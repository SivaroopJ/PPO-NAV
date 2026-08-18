# Continuous soft constraints under sparse reward

**Objective.** Evaluate this project's from-scratch PPO on a *continuous-action*
environment with *soft* (non-terminating) constraints and a *sparse* reward: zero
everywhere, one large payout at the destination, and a penalty for occupying a
forbidden region.

This is the continuous counterpart of week 2's discrete constraint work
(`RESULTS_CONSTRAINTS.md`). It deliberately reuses that work's two load-bearing
findings rather than rediscovering them, and it inherits the project's standing
rule: **never debug a new algorithm and a new environment at the same time.** The
continuous PPO path is already validated against the SB3 oracle on dense PointMaze
(`RESULTS_POINTMAZE.md`); the constraint layer is what is new here, so the
algorithm is held fixed and only the environment moves.

---

## 0. What is already true, and what this plan actually adds

Verified against `gymnasium-robotics` 1.4.2 in this venv, not assumed:

| fact | status |
|---|---|
| `ActorCritic(continuous=True)` matches the SB3 oracle on `PointMaze_UMazeDense-v3` | done, `RESULTS_POINTMAZE.md` |
| The **unsuffixed** `PointMaze_UMaze-v3` is the SPARSE variant | verified; reward ∈ {0.0, 1.0} exactly |
| `continuing_task: false` terminates on goal contact | verified; not the default |
| Dict obs → 8 float32 via `envs/adapters.py` | verified |
| `maze.cell_rowcol_to_xy()` maps maze cells to continuous xy | verified |
| Sparse PointMaze has ever been run | **NO — Stage D of `PLAN_POINTMAZE.md`, unexecuted** |
| Any continuous constraint layer exists | **NO — entirely new** |

So this plan is: execute Stage D, then build a continuous analogue of
`envs/constraints.py` on top of it.

### The one thing sparse reward fixes for free

`RESULTS_POINTMAZE.md` §4 records that on the DENSE variant with
`continuing_task=False`, **return is a perverse objective**: reward is
`exp(-distance)` per step, so reaching the goal ends the episode and forfeits all
remaining reward, and both our agent and the SB3 oracle learn to loiter near the
goal instead of entering it. Every PointMaze return in that document has to be
read with that caveat.

Sparse reward removes the perversity. Reaching the goal pays `goal_reward` once and
ends the episode; loitering pays zero. **Return becomes an honest objective again**,
and success rate and return finally agree about what is good. This is a real reason
to prefer the sparse variant beyond it being what was asked for.

---

## 1. Environment design

### 1.1 Substrate

`PointMaze_UMaze-v3` (sparse) with `continuing_task: false`, `max_episode_steps`
300 by registration. Action `Box(-1, 1, (2,))`. Later stages step up to
`PointMaze_Medium-v3` for a longer horizon.

Rationale for not writing a new continuous env from scratch: PointMaze is the
substrate on which our continuous PPO was *already* validated against an oracle. A
hand-written 2D point-mass would be faster on CPU and easier to control, but it
would need its own oracle validation before any constrained result on it could be
trusted — that is a second new thing, and the project rule forbids it. It stays in
§7 as a fallback if MuJoCo step cost dominates.

### 1.2 Reward

```
r(s, a, s') = goal_reward   if  ||achieved_goal - desired_goal|| < 0.45   (terminates)
              0             otherwise
              + penalty     for every step whose (x, y) lies in a forbidden region
```

`goal_reward` is configurable, default **10.0**. The request was for a "huge"
payout, and this delivers it — with one flagged concern, which is that scaling the
only nonzero reward also scales the critic's target range and the advantage
magnitudes, and PPO's value loss is not scale-free. A 100× payout against
`vf_coef: 0.5` and `max_grad_norm: 0.5` is a plausible way to make
`explained_variance` collapse for reasons that have nothing to do with the task.
This is why §4 Stage 2 sweeps `goal_reward ∈ {1, 10, 100}` as a first-class
experiment rather than picking a number and hoping. `normalize_reward` stays
**off** — that is a measured decision (Pendulum −920 against −213) and a sparse
signal is exactly where a running reward-scale estimate is least trustworthy.

### 1.3 Soft constraint semantics — the central design decision

A soft constraint is one that **penalises without terminating**. In GridNav a
violation bounces the agent back one cell and charges `penalty`, and the episode
runs on. The continuous analogue has three candidate mechanics:

| mechanic | what it does | verdict |
|---|---|---|
| **`penalty_only`** | charge `penalty` on every step whose xy is inside a forbidden box; physics untouched | **primary.** It is the literal definition of a soft constraint, needs no MuJoCo state surgery, and keeps the dynamics exactly those the oracle was validated on |
| `backtrack` | `set_state` back to the previous qpos | secondary at best. It discontinuously edits MuJoCo state, and the velocity would have to be zeroed or the agent re-enters immediately — that is a *different dynamical system*, not a penalty |
| repulsive force | add a force field near the region | rejected. It makes the constraint a wall, i.e. a HARD constraint, which is the opposite of the thing being studied |

**Decision: `penalty_only`, and the episode never terminates on violation.** The
`backtrack` variant is left as a config flag for a later ablation, explicitly
labelled as changing the dynamics.

Per-step charging has a consequence worth stating up front: unlike GridNav, where a
violation is one discrete event, here a slow drift through a forbidden box costs
`penalty × dwell_steps`. Cost is therefore *time-integrated*, and a fair comparison
against GridNav numbers has to compare cost per episode, not violations per episode.

### 1.4 Geometry

Forbidden regions are axis-aligned boxes in continuous xy, specified in **maze-cell
coordinates** and converted with `maze.cell_rowcol_to_xy()`. This keeps configs
readable (`forbidden_cells: [[1, 2], [3, 1]]`) and guarantees the regions line up
with the maze rather than floating at arbitrary offsets.

Invariants to enforce at construction, each with a test:
* a forbidden region may not contain the goal, or the task is unwinnable;
* a forbidden region may not contain the reset position;
* at least one collision-free path to the goal must avoid every forbidden region —
  checked by BFS over free maze cells with forbidden cells removed. If none exists
  the constraint is not soft in practice and the config must be rejected loudly.

### 1.5 Observability

Stage 1–3 use **fixed** constraint geometry. The layout is then constant across all
episodes, so it need not appear in the observation at all — the policy can absorb
it into its weights, and the observation stays the validated 8 floats.

This is a deliberate choice informed by a result measured two days ago on the
discrete side: `c_static` draws from 145,111,680 layouts and sees each roughly
**once** (0.018% coverage), and that — not partial observability — is the leading
candidate explanation for its failure. Starting continuous work at *one* layout
isolates the constraint-learning problem from the layout-generalisation problem.
Randomised geometry, which forces the constraint into the observation, is Stage 4.

---

## 2. What we already know will happen, and what to do about it

Sparse reward plus a penalty is the single hardest exploration setting in this
project. The agent must stumble into a 0.45-radius goal by chance before it sees a
nonzero reward, while a penalty actively discourages the exploration that would
find it. Two week-2 results transfer directly and should be treated as priors:

* **Potential-based shaping was worth +0.50 mean success** on the discrete static
  family (0.414 → 0.915). It is policy-invariant, so it *cannot* change the optimal
  policy — it only makes the value function learnable. It is the highest-value
  intervention and should be in from Stage 3.
* **The count bonus was a pre-registered null** (0.414 → 0.391). The prediction was
  written into the config header before running, and it held: the failure was never
  "has not found the goal", it was "cannot tell safe from unsafe, so moving is
  −EV". In continuous sparse reward the first half of that reasoning no longer
  applies — the agent genuinely has not found the goal — so a novelty bonus is
  *more* defensible here than it was there. It is scheduled, with the reasoning for
  why the previous null does not carry over, but it needs state discretisation and
  is therefore ranked below shaping and curriculum.

A third intervention is new, and is motivated by a finding from today:

* **Start-state curriculum.** Freezing GridNav's start and goal to opposite corners
  collapsed `c_static` from 0.369 to **0.000**, because random start/goal had been
  supplying an implicit curriculum — 38.8% of episodes were ≤4 steps and provided
  the frequent cheap reward the agent learned from. PointMaze's default reset is a
  fixed cell, so **that implicit curriculum does not exist here and must be added
  explicitly**: begin resets near the goal and walk the reset distribution outward
  as success crosses a threshold. This is the standard fix for sparse continuous
  goals and, given the GridNav measurement, is predicted to matter more than
  anything except shaping.

### The shaping potential, stated precisely

Φ(s) = −(shortest maze-graph distance from the agent's cell to the goal cell,
with forbidden cells removed from the graph), interpolated by the agent's
within-cell offset. Applied as `F = γΦ(s′) − Φ(s)` with `shaping_gamma == gamma`
and **Φ(terminal) := 0**, which is what makes it policy-invariant (Ng, Harada &
Russell 1999).

Two traps carry over verbatim from the discrete implementation and must be
re-tested here, not assumed:
1. **Φ must be evaluated at the very end of `step()`**, after every state mutation,
   so that Φ(s′) at step *t* is the same quantity as Φ(s) at step *t+1*. In GridNav
   this was a latent bug found by mutation testing.
2. **Evaluation must score the task's own reward, not the shaped reward.** In the
   discrete work, shaped runs were briefly scored on shaped return and reported an
   impossible +5.86 optimality. `scripts/eval.py` already forces `shaping: False`
   for GridNav; the same guard is needed for the continuous env, with a test.

---

## 3. Code plan

Nothing in `ppo/core.py`, `ppo/buffer.py` or `ppo/train.py` changes. They are
frozen and byte-identical to the validated versions; every item below is env-side
or script-side.

| file | change |
|---|---|
| `envs/continuous_constraints.py` | **new.** `ContinuousConstraintConfig` (regions, `penalty`, `cost`, `violation`, `goal_reward`), `ContinuousConstraintWrapper` (per-step containment test, penalty, `info["cost"]`, `info["violation"]`), geometry validation and the reachability BFS |
| `envs/shaping.py` | **new.** maze-graph BFS distance field + the `γΦ(s′) − Φ(s)` wrapper, Φ(terminal)=0, applied last |
| `envs/curriculum.py` or extend `envs/wrappers.py` | reset-distance curriculum; reuse `CurriculumState`'s promote/demote/patience logic, which is already written and tested |
| `envs/adapters.py` | unchanged — Dict flattening already verified |
| `ppo/utils.py` | `share_*` for any new per-sub-env state (the trap that cost Pendulum −920 vs −213 and collapsed PointMaze seed spread 25.5 → 1.7) |
| `scripts/eval.py` | force shaping off for the continuous env; report `success`, `episode_cost`, `path_length / oracle_path_length` |
| `configs/pointmaze_*.yaml` | one per stage, each changing exactly ONE thing against its predecessor |
| `tests/test_continuous_constraints.py` | new; see §5 |

### Non-negotiable inherited invariants

* `normalize_obs: true` and `share_obs_rms()` — mandatory for continuous control.
* `normalize_reward: false` — measured, not stylistic.
* Never clip the action before storing it; the env clips.
* `RolloutBuffer.minibatches` must keep the action dimension.
* `obs_rms` saved into the checkpoint and replayed **frozen** at evaluation; the
  SB3 oracle's `vecnormalize.pkl` likewise, or the oracle scores −1300 and becomes
  worse than no oracle at all.
* Cost is logged separately from reward and never folded into it. That separation
  is the on-ramp to PPO-Lagrangian (§6).

---

## 4. Staged execution

Every stage has a gate. A stage that fails its gate is debugged before the next
stage starts — that is the entire point of staging.

**Stage 0 — sparse baseline, no constraints.** `PointMaze_UMaze-v3`,
`continuing_task: false`, `goal_reward: 1.0`. Ours and the SB3 oracle, 3 seeds
each, plus a random-policy baseline.
*Gate:* our success rate is within the oracle's seed spread. If sparse reward alone
defeats both, that is a finding about the task, and Stage 3's interventions move
ahead of Stage 1. **This is Stage D of `PLAN_POINTMAZE.md` and it has never run, so
its outcome is genuinely unknown.**

**Stage 1 — the constraint layer, `penalty_only`, fixed geometry, `penalty: -1.0`.**
*Gate:* with `constraint.kind: none` the transition stream and the RNG draw order
hash **identically** to Stage 0 — the same golden-invariant discipline used for
every GridNav change, including today's `freeze_regions` flag.

**Stage 2 — reward scale.** `goal_reward ∈ {1, 10, 100}` × `penalty ∈ {−1, −5}`.
*Gate:* report `explained_variance` for every cell. The hypothesis under test is
that a large sparse payout degrades the critic; this is where §1.2's flagged
concern gets measured instead of argued about.

**Stage 3 — the interventions**, each one arm changing exactly one thing:
`ps_*` shaping · `pc_*` start curriculum · `psc_*` both · `pb_*` count bonus.
*Gate:* beat Stage 2's best on success rate *at equal or lower episode cost*. An
arm that raises success by raising violations has not solved the problem.

**Stage 4 — randomised constraint geometry.** Regions resampled per episode and
therefore *added to the observation*. This is where the discrete layout-entropy
question reappears in continuous form, and where today's `freeze_regions`
diagnostic result should inform the design directly.

**Stage 5 — scale up.** `PointMaze_Medium-v3`, more regions, longer horizon.

### Protocol, unchanged from the rest of the project

3 seeds and report the spread; both deterministic and stochastic evaluation, with
the stochastic number as the headline on any blocking constraint; a freshly
measured, config-matched random baseline per config; and 500 evaluation episodes.
Judge runs by `charts/episodic_return` rising and `losses/explained_variance`
climbing — never by policy loss, which goes to ~0 whether or not anything is being
learned.

---

## 5. Tests

The tests are the specification; a red test means the code is wrong.

* **Geometry** — a point inside/outside/on the boundary of a region; regions
  correctly converted from maze cells to xy.
* **Rejection** — a config whose forbidden region contains the goal, contains the
  reset cell, or disconnects every path to the goal must raise at construction, not
  at the step that would have hit it.
* **Softness** — a violation charges `penalty` and sets `info["cost"]`, and
  `terminated` stays `False`. This is the property that makes the constraint soft.
* **Time-integration** — dwelling N steps in a region costs `N × penalty`.
* **Golden invariant** — with `kind: none`, the stream is byte-identical.
* **Shaping is policy-invariant** — the continuous analogue of
  `tests/test_shaping.py`: discretise the maze, value-iterate the shaped and
  unshaped MDPs, assert the greedy policies match and `Q_shaped = Q − Φ(s)`.
  Mutation-test it by moving the Φ block earlier in `step()` and confirming the
  test goes red.
* **Evaluation scores the true reward** — a shaped checkpoint evaluated through
  `scripts/eval.py` reports unshaped return.
* **Shared state** — one count table / one curriculum / one `obs_rms` across all
  sub-envs, with the `SyncVectorEnv` assertion.

---

## 6. Where this is heading

Logging cost separately from reward is not bookkeeping. It is the interface
PPO-Lagrangian needs: a cost critic, a Lagrange multiplier λ updated by dual
ascent on the constraint violation, and a policy objective of
`advantage_reward − λ · advantage_cost`. Everything in this plan is the
environment and measurement scaffolding that method requires, and a continuous
sparse-reward soft-constrained benchmark with a validated unconstrained oracle is
precisely the setting in which "constrained PPO beats penalty-shaped PPO" can be
demonstrated rather than asserted.

That is the natural week-3 objective; it is explicitly **not** in scope here, and
`ppo/train.py` stays frozen until it is.

---

## 7. Risks, honestly

| risk | mitigation |
|---|---|
| Sparse reward defeats PPO entirely at Stage 0 | Stage 0 exists to find this out cheaply, before any constraint code is written. If it fails, shaping moves ahead of Stage 1 |
| A "huge" `goal_reward` destabilises the critic | Stage 2 sweeps it and reports `explained_variance` per cell |
| MuJoCo step cost dominates on 16 CPU cores | measure Stage 0 wall clock first. Fallback is a hand-written 2D point-mass, which then needs its own oracle validation — a real cost, not a free swap |
| Per-step cost is not comparable to GridNav's per-event cost | report cost per episode and dwell time separately; never put the two families' cost numbers in one column |
| `penalty_only` may be too weak to shape behaviour at all | that is itself the result — and it is why `penalty` is swept rather than fixed |

---

## 8. Visualising the agent's motion — a required deliverable, not a nice-to-have

Every stage ships a visual of how the point actually moves. On the discrete side
this repeatedly turned out to be the fastest diagnostic in the project: the ascii
rollout (`make watch`) is what revealed that 100% of greedy failures were
livelocks averaging 39.2 of 48 steps in a single cell, and that 82.6% of them were
walking into walls rather than into forbidden cells. Neither fact was visible in
any scalar chart. Continuous trajectories hide the same class of pathology —
orbiting the goal without entering it, sliding along a forbidden boundary,
oscillating against a wall — and none of it shows up in success rate.

### 8.1 What gets produced

**(a) Trajectory panels across TRAINING, not just at the end.** Checkpoints at
0%, 25%, 50%, 100% of training, each rendering ~20 evaluation rollouts over one
figure: maze walls in grey, forbidden regions hatched red, goal marked, and each
trajectory a line coloured by timestep so direction is readable without arrows.
Laid out as a row, this shows the policy's motion *evolving* — which is what makes
it a training diagnostic rather than a final screenshot. `ppo/train.py` already
saves checkpoints and stays frozen; this only requires that the intermediate ones
are kept rather than overwritten.

**(b) An animated replay** of individual episodes, reusing the pattern already
built for GridNav (`scripts/dump_rollout.py` dumps rollouts to JSON, a
self-contained HTML page replays them with a play/step/scrub control). The
continuous version dumps `(x, y, vx, vy, reward, cost, in_forbidden)` per step.
The existing viewer's structure carries over; only the renderer changes from a
grid of cells to a continuous canvas.

**(c) MuJoCo video** via the existing `make record CKPT=...` path, since PointMaze
supports `render_mode="rgb_array"` natively. Lowest effort of the three, and the
least diagnostic — it shows what happened but not the shape of the whole
distribution of what happens.

### 8.2 What each one is for

| symptom | which visual shows it |
|---|---|
| orbiting the goal without entering | (a) — a ring of trajectories with no terminations |
| dwelling in a forbidden region | (a), coloured by cost; and (b) step-by-step |
| the loitering pathology of `RESULTS_POINTMAZE.md` §4 | (a) — trajectories bunching just outside the goal radius |
| oscillation against a wall | (b) at single-step resolution |
| whether the start curriculum is actually widening | (a) — the spread of trajectory origins per checkpoint |

### 8.3 Where they go

`figures/` is tracked in git (`runs/` and `videos/` are not), so the trajectory
panels are committed alongside the numbers and the HTML viewer is published as an
artifact. A `make plot-pointmaze` target produces (a) from a run directory, so
regenerating a figure never depends on remembering an ad-hoc command line.
