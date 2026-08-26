# Week 3 — cross-geometry generalisation of the BC policies

`scripts/eval_transfer.py`. 2026-08-24, git `e90b34d`.

Sections 19–20 and question **Q10** (does it generalise to unseen grid
geometries?). Phase 3 concluded that "BC alone is the strongest method here" but
explicitly flagged that the number was measured on the **training** geometry and
was therefore not established. This tests it.

## 1. Why this test is even possible

Every PointMaze map flattens to the same 8-dimensional observation —
`achieved_goal, desired_goal, observation` — so the network transfers without
modification. That is a property of the goal-conditioned encoding, not a trick:
the policy sees its own position, its goal and its velocity, and **nothing that
names the layout**. It cannot identify which maze it is in, which is exactly what
makes this a fair test of whether it learned *navigation* or a *route*.

`scripts/eval_transfer.py` is a separate script rather than a flag on
`scripts/eval.py`, because that script deliberately forces the checkpoint's own
`env_id` — "silently evaluating a 5x5 policy on 8x8 would be a plausible-looking
lie", in its own words. Cross-geometry evaluation must be an explicit act, and
every line of output is labelled IN-DIST or TRANSFER.

## 2. Result: BC does not transfer

BC seed 1 per map, 200 episodes, greedy. **Diagonal is in-distribution.**

| trained on ↓ / evaluated on → | UMaze | Medium | Large |
|---|---|---|---|
| **UMaze** | **0.970** | 0.285 | **0.095** |
| **Medium** | 0.805 | **0.950** | 0.420 |
| **Large** | 0.650 | 0.660 | **0.980** |
| *random baseline* | *0.231* | *0.140* | *0.106* |

**In-distribution 0.95–0.98; off-diagonal 0.10–0.81.** The Phase 3 claim that BC
alone beats every PPO arm holds **only on the geometry it was trained on**.

Three readings, in decreasing confidence:

**Training on harder geometry transfers better.** Large-trained scores 0.650 and
0.660 on the two maps it never saw; UMaze-trained scores 0.285 and 0.095. The
ordering is monotone in training-map complexity and holds in both directions.

**A UMaze-only policy has learned essentially nothing transferable.** 0.095 on
Large is *below* the 0.106 random baseline. This is the sharpest possible version
of Week 2 section 9's worry that UMaze is too easy to be informative: a policy can
reach 0.970 on it while carrying no navigational competence at all.

**Even the best transfer is far from solved.** Large → Medium at 0.660 beats
random (0.140) by 4.7x but sits well below both the in-distribution 0.950 and the
planner's 1.000. *Interpretation:* the policy has learned something reusable —
corridor-following, goal-seeking — but not enough to handle unseen topology.

## 3. The normaliser is not the confound — checked

`obs_rms` is fitted to the training map, and a larger maze spans a wider
coordinate range, so a transferred policy sees inputs outside the distribution its
normaliser was built for. That is a real confound, so `--refit-rms` re-estimates
the statistics on the **target** map from a random policy.

| pair | as-is | rms refit on target |
|---|---|---|
| UMaze → Large | 0.095 | **0.030** |
| UMaze → Medium | 0.285 | **0.145** |
| Medium → Large | 0.420 | **0.325** |
| Large → Medium | 0.660 | **0.400** |

**Refitting makes transfer worse in every case.** The normaliser is not the
bottleneck; if anything the source map's statistics are load-bearing, because the
policy was fitted against that transform and changing it moves the network away
from the function it learned. "The policy does not generalise" survives; "the
normaliser does not generalise" is refuted.

## 4. The 0.103 signature appears again

Median wall clearance under transfer:

| condition | clearance | hugging |
|---|---|---|
| BC in-distribution | 0.334–0.397 | low |
| BC transferred (every off-diagonal cell) | **0.103–0.160** | high |

This is now the **fourth** independent context in which 0.103 shows up: PPO on
unsolved maps, the SB3 oracle on unsolved maps, PPO after degrading a BC policy
(Phase 3), and now BC evaluated outside its training geometry. It never appears in
a policy that is succeeding.

*Interpretation, consistent across all four but still not causally established:*
**0.103 — contact, against a ~0.10 ball radius — is the signature of a policy
operating outside its competence**, whatever produced that incompetence. It is not
specific to constraints (Week 2 attributed it to penalty shape), not specific to
PPO (the SB3 oracle does it), and not specific to failure-to-train (a well-trained
BC policy does it the moment it is moved to a maze it does not know).

`PLANNER.md` section 7 established that the geometry does not *force* contact —
the planner holds 0.38 on the same maps. So contact is something policies *do*
when they do not know what else to do.

## 5. What this changes

* **Phase 3's headline needs its scope stated.** "BC alone beats every PPO arm"
  is true in-distribution and unproven out of it. The Week 3 report must carry
  that qualification.
* **UMaze must not be used to compare methods.** A policy can score 0.970 there
  and be worse than random on Large. Week 2 suspected this; it is now measured.
* **The section 18 environment-family work is now clearly the priority**, not an
  optional extension. Single-map training does not produce a general navigator,
  and the obvious next experiment is BC on a *mixture* of maps evaluated on a
  held-out one — which is a dataset change, not a code change, and the generator
  already supports it.

## 6. Reproduction

```bash
python scripts/eval_transfer.py --checkpoint runs/bc__PointMaze_Large-v3__expert__1__*/model.pt \
  --env-id PointMaze_Medium-v3 --episodes 200
python scripts/eval_transfer.py --checkpoint ... --env-id ... --refit-rms
```

**Caveat**: one seed per map. The in-distribution numbers match the 3-seed Phase 2
means (0.969 / 0.929) closely, so seed 1 is representative, but the transfer cells
have not been replicated across seeds.
