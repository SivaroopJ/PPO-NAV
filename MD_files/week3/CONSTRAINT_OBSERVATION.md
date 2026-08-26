# Week 3 — the constraint observation contract

2026-08-24. **PPO untouched** (`git diff ppo/` = 68 insertions, 0 deletions,
0 removed/modified lines). 444 tests pass.

The audit's deepest finding was that the forbidden geometry never reaches the
policy: the agent's input is `(x, y, gx, gy, x, y, vx, vy)` and constraints enter
only through the scalar reward. This document reports what happened when that was
fixed, and it is **two results pointing in opposite directions**.

## 1. What was built

`cconstraint.observe ∈ {none, sdf, sdf_vec}`:

* `none` — **default**, byte-identical to every week-2/3 run.
* `sdf` — appends the signed distance to the nearest *currently active* region.
* `sdf_vec` — appends distance plus the unit vector pointing **out** of it.

Distance is clipped to `±observe_range` and divided by it, so the feature is in
[−1, 1] regardless of maze scale — a raw distance would carry the map's size into
the observation and destroy the layout-independence that is the point.

**Appended to `obs["observation"]`, not added as a new Dict key.** gymnasium
flattens a Dict in *sorted key order*, so a key named `constraint` would land
between `achieved_goal` and `desired_goal` and shift everything after it,
silently invalidating every 8-dim checkpoint and the `POS`/`GOAL`/`VEL` slices in
`envs/planner.py`. Extending `observation` keeps the prefix intact:

```
obs[0:2] pos | obs[2:4] goal | obs[4:6] pos | obs[6:8] vel | obs[8:] constraint
```

**`active_boxes(t)` returns the state the agent's NEXT action will meet.** This
is a lesson already paid for in `envs/constraints.py`: rendering the current
step's mask instead makes a periodic constraint silently unsolvable, because the
agent is shown a phase it can no longer act on. The *cost* is charged on the
phase of the step actually taken; only the *observation* looks one step ahead.
`test_periodic_charges_only_while_the_region_is_live` pins the distinction.

## 2. Result A — on STATIC constraints the channel is redundant and mildly harmful

`MEASURED`, 500 episodes, greedy, 3 seeds. Single variable: `observe` only.

| config | arm | cost, unobserved | cost, observed | Δ |
|---|---|---|---|---|
| wedge | positive-only | 4.911 | **10.465** | **+113%** |
| wedge | naive all-data | 13.473 | 11.758 | −13% |
| all-walls | positive-only | 15.570 | **20.686** | **+33%** |
| all-walls | naive all-data | 7.903 | 9.126 | +16% |

Success barely moved (0.945–0.982 throughout); the expert remains at 0.628–0.884.

**Worse in three of four arms.** `INFERRED`: for a *static* region the constraint
was **already derivable from (x, y)** — it is a fixed function of position — so
the channel adds representation and **zero information**, while widening the
input from 8 to 11. And BC's deficit was never perception. Phase 4 measured it as
**coverage**: Dataset A on all-walls contains *zero* near-wall states, because a
zero-cost trajectory never goes near a wall. A "distance to region" feature
cannot help a policy that has never seen a training example in which that
distance is small.

> **Observation without coverage is useless.** That is the finding, and it
> refines the Phase 4 coverage rule rather than contradicting it.

## 3. Result B — on TEMPORAL constraints the channel is strictly necessary

`kind="periodic"` was added, mirroring `envs/constraints.py`'s GridNav semantics:
the regions are forbidden while `(t % period) < duty` and free otherwise.

The claim to test is not "does it help" but "is the task even well-posed".
`MEASURED` over 12,000 steps, observations quantised to 0.1, labelled by whether
the region was live:

| observation | distinct cells | cells matching **both** phases |
|---|---|---|
| `observe="none"` (8 dims) | 10,629 | **666 (6.3%)** |
| `observe="sdf_vec"` (11 dims) | 11,319 | **0 (0.0%)** |

A cell matching both phases means **the same observation occurs when the region
is live and when it is free**, so the correct action differs and *no policy of
that observation can be optimal*. That is non-Markov, measured directly rather
than argued.

**The channel removes the ambiguity completely.** When the region is free,
`active_boxes` returns an empty array, the distance feature saturates to "nothing
forbidden", and the phase becomes visible — **without ever revealing the
future**, which keeps this on the right side of the brief's section 24.

## 4. Reading the two results together

They are not in tension:

| | is the info already in (x, y)? | does the channel help? |
|---|---|---|
| **static** | **yes** — fixed function of position | **no** — redundant, mildly harmful |
| **temporal** | **no** — depends on a hidden clock | **necessary** — 6.3% → 0% ambiguity |

So the channel is **not** a general-purpose improvement. It is a *precondition*
for the families that were previously unexpressible, and validating it on static
constraints — which is what the plan called for — produced a null that would have
been misleading if taken as the verdict on the whole idea.

## 5. Honest limits

* **No learning experiment on `periodic` yet.** Section 3 establishes the task is
  ill-posed without the channel and well-posed with it. It does **not** show that
  a policy trained with the channel actually solves it.
* **The planner is not time-aware.** It plans against all boxes regardless of
  phase, so it produces a *conservative* expert that always avoids the region.
  That is zero-cost and therefore a valid demonstrator, but it never exploits the
  free window — so BC on it would learn to ignore the phase, and the channel
  would look useless again for the wrong reason. **A time-aware planner
  (Dijkstra over (x, y, t)) is the prerequisite for the temporal BC experiment.**
* Static results are 3 seeds; the ambiguity measurement is a single 12,000-step
  sample at one quantisation (0.1). The effect is large and the direction is not
  in doubt, but the exact percentage is not a precise quantity.
* `dynamic` (moving regions) and `trigger_lockout` (conditional) are **not
  implemented**. `periodic` was chosen first because it is the cheapest family
  that makes the observation question decidable.

## 6. Next

1. **Time-aware planner** — Dijkstra over `(x, y, t)` with the phase-dependent
   free set. This is the blocker for every temporal learning experiment.
2. Then BC + PPO on `periodic`, `observe="none"` vs `sdf_vec` — the learning
   counterpart of section 3.
3. Then `dynamic` and `trigger_lockout`, which reuse the same `active_boxes` hook.
