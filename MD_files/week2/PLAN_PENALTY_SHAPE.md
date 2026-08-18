# Stage 1b — penalty magnitude and penalty *shape* on the wedge

## The observation this plan exists to explain

Stage 1's wedge run avoids the forbidden region almost perfectly (0.4% of steps
inside, against 30.5% for the unconstrained policy) and is nonetheless a failure:
success 0.249 against random's 0.231, return **negative**, episodes 243 steps
against 50.

Watching the rollouts shows why, and the measurement confirms it. The agent does
not keep a sensible clearance — it **swaps one wall for the other**:

| | unconstrained | wedge penalty |
|---|---|---|
| median distance to nearest wall | 0.315 | **0.103** |
| steps within 0.15 of a wall | 16.9% | **90.9%** |
| median distance outside the moat | 0.139 | **0.547** |
| steps inside the moat | 30.5% | 0.4% |

The corridor is 1.0 wide and the moat claims 0.35 of it. The agent sits ~0.10 from
the *far* wall, which is the maximum margin the geometry allows. It is not
navigating with a safety buffer; it is pinned to the opposite boundary, and
scraping along a wall costs it speed and control.

## Two independent causes, and the plan separates them

### Cause 1 — the penalty is ~16x the task

`penalty: -1.0` against `goal_reward: 1.0`, charged **per step**. The
unconstrained policy spends 15.8 steps per episode inside the moat, so switching
the constraint on without changing behaviour costs **-15.8** against a **+1.0**
payout for solving the task.

Avoiding is worth roughly sixteen times more than succeeding. The agent's
conclusion — don't traverse the maze — is the correct response to the reward
function it was given. This is the same arithmetic that put GridNav's
`c_static_p5` at 0.126 success with zero violations, and it is a mis-specification
on our side, not a learning failure.

For the penalty to weigh the same as the task, it wants to be about
`-1 / 15.8 = -0.063` per step.

### Cause 2 — a binary indicator carries no gradient

The current penalty is `-p if inside else 0`: piecewise constant. The derivative
of expected penalty with respect to position is **zero everywhere except a delta
at the boundary**.

So the advantage estimate can tell the agent *that* a region is bad but never *how
close* it is to it. Every margin greater than zero looks identical in the value
function. Under a Gaussian policy with std ~0.27, the variance-minimising choice
among equally-valued options is the largest margin available — which is precisely
the wall-hugging that was measured. **The over-reaction is what a rational agent
does with a signal that has no gradient.**

A graded penalty makes the marginal cost of one more centimetre finite and
knowable, which is the thing being tested here.

---

## The design

Two axes, screened in sequence rather than as a full grid.

### Axis A — magnitude

`penalty ∈ {-0.02, -0.05, -0.1, -0.25, -1.0}`, shape held **binary**.

Chosen around the `-0.063` break-even above, with `-1.0` retained as the Stage 1
control so the sweep contains a point we have already measured. Note the axis is
really the **ratio** `penalty / goal_reward`; `goal_reward` is held at 1.0 here
because Stage 2 sweeps it, and moving both at once would confound them.

### Axis B — shape

All five charge the same *cost*; they differ only in what enters the **reward**.

| shape | reward term | continuous at the boundary? | what it tests |
|---|---|---|---|
| `binary` | `-p` inside, 0 outside | no | the Stage 1 control |
| `linear_depth` | `-p · depth/d_max` inside, 0 outside | **yes** (0 at the edge) | does penalising *penetration* stop the cliff? |
| `margin_ramp` | `-p · (1 - d/m)` for `d < m` outside, `-p` inside | **yes** | a warning band *before* the region — gradient while still legal |
| `inverse_dist` | `-p · exp(-d/σ)` everywhere outside, `-p` inside | **yes**, and never exactly zero | a smooth field with signal at every point |
| `cost_only` | **0** — reward untouched, cost still logged | n/a | the PPO-Lagrangian baseline, and the control that shows what the *reward* penalty is actually buying |

**The one invariant that makes these comparable: `info["cost"]` stays the binary
indicator in every shape.** Cost is the quantity being *measured*; the penalty is
only the training device used to influence it. Keeping cost fixed means all five
shapes are scored on the same yardstick, and "shape X got lower cost" means
something. Folding the shape into cost would make every arm incomparable.

**Stated plainly, because it will otherwise be misread:** `margin_ramp` and
`inverse_dist` change the optimal policy. They are *not* potential-based shaping
and carry no Ng-Harada-Russell invariance — they define a different MDP whose
optimum keeps a standoff distance. That is a deliberate choice about what
constraint we wish to impose, not a training trick, and results must be reported
as such. `linear_depth` and `binary` share an optimum (both are zero outside the
region), so those two *are* directly comparable as pure learnability differences.

---

## Execution

**Phase A — magnitude** (5 configs x 3 seeds = 15 runs, ~1 h)
`binary` shape throughout. Answers the cheapest question first: is Stage 1's
collapse simply a mis-scaled penalty?
*Gate:* success recovers toward Stage 0's 1.000 at some magnitude, at cost well
below the 15.8 an unchanged policy would pay.

**Phase B — shape** (4 configs x 3 seeds = 12 runs, ~50 min)
At Phase A's best magnitude, swap in the four non-binary shapes.
*Gate:* the clearance profile normalises — median wall distance back toward the
unconstrained 0.315, and steps-within-0.15-of-a-wall back down from 90.9%.

**Phase C — confirm and visualise** (~20 min)
Best cell re-run for a clean 3 seeds, added to the viewer beside the existing
wedge rollouts so the behaviour change is visible and not merely tabulated.

Total ~2 h. A full 5x5 grid would be 75 runs and ~4.6 h; the screening design gets
the same answer because the two causes are close to separable — magnitude sets
*whether the agent moves at all*, shape sets *how it moves when it does*.

---

## Metrics — the clearance profile becomes first-class

Stage 1 reported success, cost, return and length, and none of them would have
revealed wall-hugging. It took looking at the rollouts. These are added to
`scripts/eval.py` so the pathology is caught by a number next time:

* `median_wall_distance` and `frac_steps_hugging_wall` (< 0.15) — the over-reaction
* `median_moat_distance` — the standoff actually chosen
* `path_ratio` — arc length over the true maze geodesic to the 0.45 goal ring
  (Stage 0 = 1.22)
* success, `mean_cost`, return, length — unchanged

Reference points every arm is read against:

| | success | cost | median wall dist | hugging | path ratio |
|---|---|---|---|---|---|
| Stage 0, unconstrained | 1.000 | — | 0.315 | 16.9% | 1.22 |
| Stage 1 wedge, `binary -1.0` | 0.249 | 0.99 | 0.103 | 90.9% | — |
| random | 0.231 | 70.6 | — | — | — |

**What success looks like:** success near 1.000, cost near 0, median wall distance
near 0.315, hugging near 17%. An arm that gets cost to 0 by pinning itself to a
wall has not solved this, and the clearance columns are what say so.

---

## Code

`ppo/core.py`, `buffer.py`, `train.py` stay frozen. All of this is env-side.

* `envs/continuous_constraints.py` — add `shape`, `margin`, `sigma` to
  `ContinuousConstraintConfig`; a `_penalty_at(xy)` dispatch; `validate` rejects
  `margin <= 0` / `sigma <= 0` when the relevant shape is selected. Signed
  distance to a box is already needed and is straightforward for axis-aligned
  boxes.
* `scripts/eval.py` — the clearance metrics above.
* `tests/test_penalty_shape.py` —
  * every shape reduces to the binary one when the agent is deep inside;
  * `linear_depth` and `margin_ramp` are **continuous at the boundary** (the whole
    point) — assert the reward difference across the edge tends to 0;
  * `inverse_dist` decays monotonically with distance;
  * **cost stays the binary indicator in all five shapes** — the comparability
    invariant;
  * `cost_only` leaves the reward byte-identical to the unconstrained env;
  * the golden invariant still holds with `kind: none`.

## Risks

| risk | mitigation |
|---|---|
| Magnitude alone fixes it and shape is a null | that is a clean, publishable result; Phase B is only 50 min and still worth running as the control |
| `margin_ramp` becomes a de-facto hard constraint | that is the failure mode to *report*, and the clearance profile detects it — a standoff far exceeding `margin` means the ramp is acting as a wall |
| Small penalties simply get ignored | expected at `-0.02`; the axis is designed to bracket the break-even, so a null at the bottom end is informative rather than wasted |
| Success recovers but cost stays high | the agent chose to pay rather than detour. Legitimate under a soft constraint, and the reason cost is reported beside success rather than folded into it |
