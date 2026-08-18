# Week 2 — Soft constraints, from discrete grids to continuous control

**PPO from scratch · GridNav · PointMaze · 381 tests · CPU only**

This week took one question end to end: **what does it take for a policy-gradient
agent to satisfy a soft constraint — a rule that charges you but never stops
you?** It starts on an 8×8 grid where the answer turned out to be about
*representation*, and ends in continuous control where it turned out to be about
*the shape of the reward*.

Three results are worth the reader's time:

1. **Two interventions took the discrete static-constraint family from 0.414 to
   0.953 mean success** without touching the observation, the network, or the
   algorithm.
2. **The residual failure was diagnosed and then proved**: collapsing layout
   entropy — nothing else — moved `c_static` from 0.369 to 0.887 and
   `c_static_p5` from 0.126 to 0.875.
3. **In continuous control, *where* the constraint sits matters more than what it
   costs.** Constraining every wall — rather than one region — eliminated the
   pathological behaviour outright: wall-hugging fell from 90.9% to **1.0%**, and
   the best seeds solve the maze at 1.000 success in 46–48 steps, *faster and with
   more clearance than the unconstrained policy*.

**Interactive artifacts**

| | |
|---|---|
| [PointMaze rollout viewer](https://claude.ai/code/artifact/cce0b07d-9b81-4775-84e0-b2003f4a35d7) | Nine policies, animated, play/scrub/compare |
| [Phase A — penalty magnitude ladder](https://claude.ai/code/artifact/e2e60ac0-111e-4e98-b170-aba9d193ece6) | Five magnitudes across a 50× range |
| [Phase B — penalty shape frontier](https://claude.ai/code/artifact/a5dff07a-27a7-4c2d-944e-0290b57222cf) | Five ways of charging, and the trade curve |
| [Where the constraint sits](https://claude.ai/code/artifact/a3c807e9-d4ee-4c3c-9228-0172831c052b) | Constraint geometry — the result that actually worked |

All four are also committed as self-contained HTML in [`artifacts/`](../../artifacts/),
so the report does not depend on an external service staying up. Open any of them
straight from a checkout; `artifacts/src/` holds the templates and rollout data
needed to regenerate them.

---

## 1. The discrete problem: static soft constraints under full observability

GridNav's soft constraint bounces the agent back one cell and charges a penalty;
the episode continues. Week 2's original sweep left the static family badly
short — `c_static` at 0.369 success against a **0.285 random baseline**.

The constraint on the work was deliberate and narrow: **improve this without
reducing the observation.** An earlier follow-up had reached ~1.000 by cropping
to a 5×5 egocentric window and handing the agent a precomputed goal vector. That
result was discarded — the window destroys full observability and the goal vector
hands over the very quantity the agent should be learning.

Four arms were run, each changing exactly one thing, all at 192 inputs, 1M steps,
3 seeds:

| config | week 2 | + BFS shaping | + count bonus | + curriculum | + shaping & curriculum |
|---|---|---|---|---|---|
| `static` | 0.369 | 0.962 | 0.337 | 0.978 | 0.963 |
| `static_big` | 0.184 | 0.862 | 0.203 | 0.257 | **0.904** |
| `static_p5` | 0.126 | 0.707 | 0.111 | 0.655 | **0.945** |
| **mean** | **0.414** | 0.915 | 0.391 | 0.853 | **0.953** |
| configs ≥ 0.94 | 1/8 | 5/8 | 1/8 | 6/8 | **7/8** |

**Shaping** is Φ(s) = −(shortest legal path to the goal), applied as
`γΦ(s′) − Φ(s)`. It is policy-invariant (Ng, Harada & Russell 1999), so it
*cannot* change what is optimal — it only makes the value function learnable.
**Curriculum** ramps the penalty −0.25 → −1.12 → −5.0 as success crosses 70%, so
the agent learns to navigate before it learns to be careful.

**The count bonus was a pre-registered null.** The prediction was written into the
config header before the run: the failure was never "hasn't found the goal", it
was "can't tell safe from unsafe, so moving is negative-EV" — and rewarding
novelty sends the agent into cells it still cannot classify. 0.414 → 0.391.

---

## 2. Why it still wasn't finding the shortest path

Full observability, and yet the constrained agent is far from optimal. Backward
induction gives the exact optimum — 100% success, 0 violations, 100% shortest
path — so the target exists. The measured picture:

* `c_none`: **99.0%** of episodes *exactly* optimal.
* Best constrained arm, greedy: **96.9%** exactly optimal, +0.06 steps — but only
  47.7% success.
* **100% of greedy failures are livelocks**, mean 39.2 of 48 steps in one cell.
  **82.6% walk repeatedly off the grid; only 8.5% into a forbidden cell.**

Path quality was never the problem. Success rate was. The candidate explanation
came from counting the input space:

| | possible layouts | training episodes | coverage | times each seen |
|---|---|---|---|---|
| `c_none` | 4,032 | 155,457 | — | **~38.6×** |
| `c_static` | **145,111,680** | 26,190 | **0.018%** | **~1×** |

`c_none` sees every possible task ~39 times and can essentially memorise.
`c_static` sees each task **once** and never again. Under an absolute-coordinate
one-hot encoding with no weight sharing across positions, "forbidden cell one step
to my left" is 64 unrelated input indices with independent weights.

### The diagnostic, and the first attempt at it that failed

**Variant A** froze the start and goal. It cut layouts 4,032× — and made
performance *worse*, 0.369 → 0.000. It was confounded: freezing the corners also
pins the shortest path at **14, the maximum**, a distance that occurs in **0.1%**
of normal episodes against a mean of 5.42, with **38.8%** of episodes at ≤4 steps.
Random start/goal had been acting as an **implicit curriculum**, and removing it
moved two variables in opposite directions.

**Variant B** did the opposite — froze the forbidden cells, kept start and goal
random. Layout count 145,111,680 → 3,660, matching `c_none`'s 4,032, with the
difficulty distribution untouched:

| config | success | Δ | episode cost |
|---|---|---|---|
| `c_static` (week 2) | 0.369 | — | 0.734 |
| **frozen layout** | **0.887** | **+0.519** | **0.002** |
| `c_static_p5` (week 2) | 0.126 | — | 0.721 |
| **frozen layout** | **0.875** | **+0.749** | **0.001** |
| second layout (`freeze_seed 7`) | 0.717 | +0.348 | 0.000 |
| `c_none` control | 0.997 | — | 0.000 |

**Confirmed.** Cost collapsing to ~0.002 rules out the alternative explanation
that the penalty geometry was at fault, and `static_p5` — the config that looked
like a reward-weighting problem — benefits *most*.

---

## 3. Temporal families: time-indexed shaping

Stage 2b applies `shaping_potential: bfs_dynamic`, a potential recomputed against
the constraint state at each step (Devlin & Kudenko 2012).

| config | week 2 | + `bfs_dynamic` | Δ |
|---|---|---|---|
| `lock_ep` | 0.174 | **0.879** | +0.705 |
| `lock_t20` | 0.332 | **0.864** | +0.532 |
| `periodic_4_1` | 0.284 | **0.895** | +0.611 |
| `periodic_6_3` | 0.210 | **0.880** | +0.670 |
| `moving_k2` | 0.712 | 0.599 | **−0.113** |
| **mean** | **0.342** | **0.823** | **+0.481** |

Four of five families go from near-random to ~0.88. **`moving_k2` is a genuine
regression** and the cost column says why: 0.773 → 1.290, *more* violations. When
the regions random-walk, the field computed at step *t* describes a layout that
has already moved — the potential is actively misleading.

This result also collected on a latent bug fixed earlier in the week: the shaping
block had to be moved to the very end of `step()`, after the region motion, the
goal motion and `advance_to(t+1)`, so that Φ(s′) at step *t* is the same quantity
as Φ(s) at step *t+1*. Mutation-tested — restoring the old placement turns
`tests/test_shaping.py` red.

---

## 4. Continuous control: PointMaze with sparse reward

`PointMaze_UMaze-v3`, sparse reward (0 everywhere, 1.0 on goal contact, episode
ends), `continuing_task: false`, 300-step limit. Verified rather than assumed: the
**unsuffixed** id is the sparse variant, and its rewards are exactly {0.0, 1.0}.

Sparse reward removes a trap documented earlier in the project: under *dense*
reward with `continuing_task=False`, reaching the goal forfeits the remaining
reward, and both our agent and the SB3 oracle learned to loiter beside it. Under
sparse reward, return and success finally agree.

### Stage 0 — the unconstrained ceiling

**1.000 success on all three seeds**, against a 0.231 random baseline, 50 steps,
paths **1.22×** the true maze geodesic.

A diagnostic that mattered later: the policy **corners by grazing walls** —
minimum centre-to-wall distance 0.068 against a ball radius of ~0.10, moving
**17% faster** near a wall than in open space, median clearance 0.315, 16.9% of
steps within 0.15 of a wall.

### Stage 1 — the constraint layer

Soft constraint = **`penalty_only`**: charge for every step inside a forbidden
box, physics untouched, episode never ends. The alternatives were rejected on
principle — teleporting the agent back edits MuJoCo state and defines a *different
dynamical system*; a repulsive force turns the region into a wall, i.e. a *hard*
constraint.

Two facts the build turned up that the plan had wrong:

* **Whole-cell regions are impossible on UMaze.** Its seven free cells form a
  **path graph**; removing any interior cell disconnects the maze. Sub-cell boxes
  are the fix, and are the natural continuous formulation — a region can block
  part of a corridor and leave a gap the point mass squeezes through, which has no
  discrete analogue.
* **Every free cell centre is also a goal/reset location**, so a box centred on a
  cell forces a violation on the winning step of every such episode.

| config | exposure | success | cost/ep | predicted cost | steps |
|---|---|---|---|---|---|
| Stage 0, unconstrained | — | 1.000 | — | — | 50 |
| hotspot (routable) | 12.0% | **0.936** | 0.332 | 6.2 | 75 |
| connector (unavoidable) | 6.4% | 0.608 | 0.370 | 3.3 | 160 |
| **wedge moat** (routable, wide) | **30.5%** | **0.249** | 0.987 | 15.8 | 243 |
| random | — | 0.231 | 70.6 | — | — |

All three came in **9–19× below** the pre-registered cost, so `penalty_only`
teaches avoidance robustly. But the wedge — one distributed rule, "keep 0.35 clear
of the divider" — collapsed to random-level success with a **negative** return.

---

## 5. Stage 1b — why the wedge failed, and what actually explains it

The rollouts showed the mechanism, and the measurement confirmed it. The agent did
not learn a sensible clearance; it **swapped one wall for the other**:

| | unconstrained | wedge penalty |
|---|---|---|
| median distance to nearest wall | 0.315 | **0.103** |
| steps within 0.15 of a wall | 16.9% | **90.9%** |
| steps inside the forbidden region | 30.5% | 0.4% |

![Trajectories across five penalty treatments](../../figures/pointmaze_shape_rollouts.png)

*20 rollouts per policy. Hatched box is the forbidden region; red trajectories
timed out. Left to right, the paths move from filling the maze interior to tracing
its perimeter.*

### Phase A — magnitude is not the explanation

Five magnitudes across a 50× range, binary indicator throughout.
**[Interactive version →](https://claude.ai/code/artifact/e2e60ac0-111e-4e98-b170-aba9d193ece6)**

| penalty | success | cost | wall dist | hugging |
|---|---|---|---|---|
| none | 1.000 | — | 0.315 | 16.9% |
| −0.02 | 0.825 | 3.135 | 0.167 | 51.4% |
| −0.05 | 0.547 | 1.684 | 0.103 | 80.0% |
| −0.10 | 0.691 | 1.536 | 0.103 | 75.4% |
| −0.25 | 0.529 | 1.600 | 0.148 | 68.5% |
| −1.00 | 0.249 | 0.987 | 0.103 | 91.5% |

**0 of 5 pass.** Even at −0.02, where the constraint costs ~0.06 an episode
against a +1.0 payout and should be nearly ignorable, the agent still spends
**51.4%** of its steps against a wall. Success is **non-monotone** in magnitude,
so a single scalar is not controlling the outcome.

*A prediction that failed:* I argued the interesting behaviour would sit near
−0.063, where expected penalty equals the goal reward. −0.05 and −0.10 are among
the worst.

### Phase B — and shape is not the explanation either

The hypothesis: a binary indicator is piecewise constant, so its derivative w.r.t.
position is zero everywhere except a delta at the boundary. The agent learns
*that* the region is bad, never *how close* it is — and among equally-valued
options, a Gaussian policy minimises variance by taking the largest margin.

Five ways of charging, all at −0.10.
**[Interactive version →](https://claude.ai/code/artifact/a5dff07a-27a7-4c2d-944e-0290b57222cf)**

| arm | success | cost | wall dist | hugging | return |
|---|---|---|---|---|---|
| none (Stage 0) | 1.000 | — | 0.315 | 16.9% | +1.000 |
| **cost_only** | **1.000** | **15.906** | **0.318** | **20.2%** | +1.000 |
| linear_depth | 0.711 | 4.913 | 0.112 | 66.8% | +0.652 |
| binary | 0.691 | 1.536 | 0.103 | 75.4% | +0.538 |
| margin_ramp | 0.316 | 1.009 | 0.103 | 90.3% | −0.057 |
| inverse_dist | 0.161 | 0.960 | 0.103 | 93.5% | −0.993 |

**Refuted.** `linear_depth` — the decisive arm, since it shares `binary`'s optimum
and so differs only in learnability — improved hugging just 75.4% → 66.8%. And the
two shapes with the *most* gradient made it **worst**. In hindsight that is not a
learning failure: extending the penalty outside the region makes fleeing to the
far wall the genuine optimum of the MDP those shapes define.

![Wall-hugging by treatment](../../figures/pointmaze_clearance_profile.png)

### What replaced the hypothesis

`cost_only` landed exactly on its pre-registered prediction: **1.000 success on
all three seeds**, clearance indistinguishable from unconstrained, 49 steps —
while paying the full **15.906** cost. Its reward is the bare task reward, so it
proves two things at once: nothing but the reward penalty moves behaviour, and
**the maze is solvable at 1.000 while ignoring the constraint**.

![The success/cost frontier](../../figures/pointmaze_penalty_frontier.png)

Every arm appears to lie on one smooth trade curve, which suggested a strong
conclusion: *a fixed scalar penalty cannot reach the constrained optimum here.*

**That conclusion was wrong, and Phase C is why it was tested rather than
written down.**

### Phase C — the falsification test, and the retraction

Phases A and B swept the two axes *separately*: magnitude with the binary
indicator only, shape at one magnitude only. The untested corner of the grid was
the best shape at a cheap price — exactly where a good answer would hide. So
`linear_depth` was run at −0.05 and −0.02, **reported per seed**:

| arm | seed | success | cost | wall dist | hugging | steps |
|---|---|---|---|---|---|---|
| unconstrained | — | 1.000 | — | 0.315 | 16.9% | 50 |
| **linear_depth −0.05** | **1** | **1.000** | **5.856** | **0.324** | **15.8%** | **51** |
| linear_depth −0.05 | 2 | 0.732 | 6.236 | 0.103 | 64.5% | 119 |
| **linear_depth −0.05** | **3** | **1.000** | **5.440** | **0.323** | **15.6%** | **54** |
| cost_only (ignores it) | — | 1.000 | 15.906 | 0.318 | 20.2% | 49 |

Two of three seeds are **essentially perfect on every column** — success matching
unconstrained, clearance 0.324 against 0.315, hugging 15.6% against 16.9%, 51
steps against 50 — while cutting cost from 15.9 to **5.4**, with no success
sacrificed. Interpolating the Phase B curve predicts 0.784 success at that cost;
the measured mean is 0.911, **+0.127 above the line**.

**The frontier was an artifact of averaging over a bimodal outcome
distribution.** The failure is an optimisation basin that some seeds fall into,
not a reward-specification trade-off — a different problem with different
remedies (seed robustness, entropy scheduling, curriculum) rather than "you need
a Lagrangian". Every mean in Phase B should be read with that caveat.

A dual method is still worth trying, but the argument for it is now much weaker
than Phase B implied.

---

## 6. Constraint geometry: where the region is matters more than how it is priced

Two further geometries, both held at `linear_depth −0.05`. Both validated at
construction — no goal or reset location swallowed, and a zero-cost path exists
between every (reset, goal) pair for a ball of radius 0.10.

* **Tighter wedge moat** — the same single region around the central divider,
  inflated 0.35 → 0.45, narrowing the free corridor from 0.65 to 0.55.
* **All walls** — 18 boxes, every wall cell inflated, leaving a free channel down
  the middle of every corridor. The constraint reads *"stay off the walls,
  everywhere"*, and it exists to close the escape route: under the wedge moat the
  agent avoided the region by pressing against the **opposite** wall, and here
  there is no opposite wall to flee to.

| region | free space | seed 1 | seed 2 | seed 3 | mean success | mean cost | hugging |
|---|---|---|---|---|---|---|---|
| unconstrained | — | — | — | — | 1.000 | — | 16.9% |
| wedge 0.35 | corridor 0.65 | 1.000 | 0.732 | 1.000 | 0.911 | 5.84 | 32.0% |
| wedge **tightened** | corridor 0.55 | 0.700 | 0.688 | 0.722 | 0.703 | 9.49 | **57.7%** |
| **all walls 0.25** | channel 0.50 | **1.000** | **1.000** | 0.566 | 0.855 | **5.02** | **1.0%** |
| all walls 0.35 | channel 0.30 | 1.000 | 0.562 | 0.748 | 0.770 | 13.00 | 0.3% |

![Constraint geometry comparison](../../figures/pointmaze_geometry_allwalls.png)

**[Interactive version — all seven policies, per-seed table →](https://claude.ai/code/artifact/a3c807e9-d4ee-4c3c-9228-0172831c052b)**

**The two directions have opposite effects, and only one of them works.**

*Tightening the wedge made things worse* — 0.911 → 0.703, and hugging rose 32.0%
→ 57.7%. Less room makes pressing the far wall *more* attractive, not less. The
pathology is about the escape route, not the size of the gap.

*Constraining every wall eliminated the pathology outright.* Hugging fell to
**1.0%** — below the unconstrained 16.9% — and median clearance rose to **0.418**,
*better than unconstrained*. Seeds 1 and 2 reach 1.000 success in **46–48 steps**,
faster than the unconstrained policy's 50, at a quarter of `cost_only`'s cost.
Removing the alternative wall did not merely block the bad strategy; it made the
good one — drive down the centre of the corridor — the only zero-cost option, and
that also happens to be what good navigation looks like.

**Bimodality persists but its character changed.** `all walls` seed 3 still fails
at 0.566 — yet *not* by hugging (0.8%). It is simply slow (157 steps). The basin
was not removed, only relocated, which is further evidence the residual problem is
optimisation rather than reward design.

*Tightening all-walls to a 0.30 channel* (against a 0.20 ball diameter) pushed cost
back up to 13.0: with almost no room, the agent cannot avoid the walls whatever it
does, and the constraint stops being satisfiable in practice even though a
zero-cost path formally exists.

---

## 7. What was built

| area | added |
|---|---|
| `envs/constraints.py` | `freeze_regions` / `freeze_seed` — layout-entropy control, drawn from a private RNG so it is identical in training and evaluation |
| `envs/continuous_constraints.py` | **new** — config, wrapper, exact signed distance to axis-aligned boxes, five penalty shapes, geometry validation, zero-cost-path BFS |
| `envs/grid_nav.py` | inverted placement order under frozen layouts (regions first, agent/goal around them) |
| `ppo/core.py` | one-line fix: `act()` crashed on a single unbatched observation, which is how `eval.py` calls it |
| `scripts/eval.py` | the **clearance profile** — `median_wall_distance`, `frac_steps_hugging_wall` |
| `scripts/rollout_pointmaze.py` | **new** — dumps rollouts with the checkpoint's own constraint geometry |
| `scripts/make_shape_configs.py` | **new** — Phase B config generator |
| tests | **194 → 381** |

### Invariants held throughout

`ppo/core.py`, `ppo/buffer.py`, `ppo/train.py` stay byte-identical apart from the
one crash fix, which is in a helper training never calls. The **golden transition
stream** — the `(obs, reward, terminated, truncated, info)` hash plus RNG draw
order — was re-verified after every env change and never moved:
`7615e0ba9469072ed34a23a1ed88ecf47f3636a9aecab9320083ad870a60b0e8`.

---

## 8. Mistakes worth recording

Kept because each one changed a result or nearly did.

* **Variant A was confounded.** Freezing start/goal removed an implicit curriculum
  as well as entropy. Caught by measuring the shortest-path distribution, and it
  led directly to Variant B, which is the cleaner experiment.
* **A config generator emitted `exp_name` on a comment line.** YAML never saw it,
  all four Phase B configs fell back to the default, and run directories —
  `{env}__{exp_name}__{seed}__{ts}` — **collided across configs** when launched in
  the same second. Twelve runs landed in eight directories, each mixing one run's
  config with another's checkpoint. Detected by three directories sharing a
  timestamp but holding different shapes. Cost 46 minutes; the alternative was a
  plausible table attributing results to the wrong arms.
* **Sampling evaluation had never run on a continuous env**, so a shape bug in
  `act()` sat undiscovered. Every existing test passed *batched* observations.
* **Three predictions failed**: the −0.063 break-even, the gradient hypothesis,
  and the frontier conclusion itself. All are recorded above rather than quietly
  dropped. The third is the instructive one — it was reached by *reinterpreting* a
  hypothesis that had just been refuted, which is exactly the situation where a
  conclusion is most likely to be flattering and wrong, and it survived less than
  half an hour of deliberate attack.

---

## 9. Open

* **Seed robustness is now the open problem, not reward design.** The best
  settings reach a near-ideal policy in 2 of 3 seeds and fall into a basin in the
  third. Entropy scheduling, a start-state curriculum, and simply running more
  seeds are the obvious next probes.
* **PPO-Lagrangian** remains worth trying — cost is already separated from reward
  and a validated oracle exists — but Phase C weakened the argument for it
  considerably. A fixed penalty *can* reach a good policy here; it just does not
  do so reliably.
* **The lossless egocentric canvas** (a 15×15 agent-centred board: verified
  bijective, 192 → 675 inputs, no information added or removed) remains the only
  proposal that attacks the discrete diagnosis head-on. Deferred, not dropped.
* **`moving_k2`'s regression** under `bfs_dynamic` is understood in outline but
  not measured in detail.
* **UMaze may be too easy** to discriminate: solved at 1.000 unconstrained leaves
  no headroom, the same trap that made an earlier GAE ablation a null result.
