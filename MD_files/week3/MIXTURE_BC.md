# Week 3 — BC on a mixture of maps

2026-08-24, git `e90b34d`. `bc/train.py::load_mixture`, `scripts/eval_transfer.py`.

Answers section 16's research question directly:

> Does diversity of demonstrations improve generalization more than simply
> increasing the number of optimal demonstrations?

and implements section 19's **environment-level split**: train on a set of maps,
evaluate on one that was never seen.

## 1. Protocol

Leave-one-out over four maps (UMaze, Open, Medium, Large), 3 seeds, 200 evaluation
episodes on the held-out map via `scripts/eval_transfer.py`, which requires the
target map to be named explicitly so a multi-map policy can never be silently
scored on one map and reported as general.

**The size-matched control is the point of the design.** A 3-map mixture has
roughly 3x the transitions of a single-map set, so a naive comparison confounds
DIVERSITY with QUANTITY — and "more data helps" is not the claim under test.
`--max-episodes-per` caps episodes taken from each source, sampled with a fixed
RNG rather than as a prefix (the generator emits modes in order, so a prefix would
silently select only the first mode).

The matched mixture ends up **smaller** than the single-map baseline it is
compared against, because the held-out-map baselines are trained on the longest
maps:

| arm | episodes | transitions |
|---|---|---|
| single: Medium only | 1000 | 78,034 |
| MIX matched (hold out Large) | 999 | **58,161** |
| single: Large only | 1000 | 133,541 |
| MIX matched (hold out Medium) | 999 | **77,832** |
| MIX full (hold out Large) | 3000 | 175,024 |
| MIX full (hold out Medium) | 3000 | 230,531 |

So the matched arms are a **conservative** test: they win, if they win, with 25%
and 42% *less* data than the single-map baseline.

## 2. Result: diversity beats quantity, clearly

### Held-out map = Large (never seen in training)

| arm | per seed | mean | clearance |
|---|---|---|---|
| single: UMaze only | 0.095 / 0.170 / 0.225 | 0.163 | 0.103 |
| single: Medium only | 0.340 / 0.420 / 0.555 | 0.438 | 0.103 |
| **MIX UMaze+Open+Medium (matched)** | 0.535 / 0.570 / 0.600 | **0.568** | 0.103 |
| **MIX UMaze+Open+Medium (full, 3x)** | 0.575 / 0.655 / 0.655 | **0.628** | 0.104 |
| *in-distribution Large BC* | | *0.929* | *0.325* |
| *random* | | *0.106* | |

### Held-out map = Medium (never seen in training)

| arm | per seed | mean | clearance |
|---|---|---|---|
| single: UMaze only | 0.285 / 0.345 / 0.365 | 0.332 | 0.103 |
| single: Large only | 0.560 / 0.660 / 0.675 | 0.632 | 0.150 |
| **MIX UMaze+Open+Large (matched)** | 0.715 / 0.810 / 0.865 | **0.797** | 0.171 |
| **MIX UMaze+Open+Large (full, 3x)** | 0.785 / 0.810 / 0.845 | **0.813** | 0.200 |
| *in-distribution Medium BC* | | *0.969* | *0.354* |
| *random* | | *0.140* | |

**Diversity is worth far more than quantity.**

| comparison | Δ success | Δ data |
|---|---|---|
| single Medium → MIX matched (hold Large) | **+0.130** | **−25% data** |
| single Large → MIX matched (hold Medium) | **+0.165** | **−42% data** |
| MIX matched → MIX full (hold Large) | +0.060 | +200% data |
| MIX matched → MIX full (hold Medium) | +0.016 | +196% data |

Adding a *third of the data* but from **different maps** buys +0.13 to +0.17.
Tripling the data from the **same** maps buys +0.016 to +0.060. On the Medium
holdout the separation is clean at the seed level: single-Large spans
0.560–0.675 and the matched mixture spans 0.715–0.865, with no overlap.

## 3. Secondary observations

**Clearance recovers with diversity.** On the Medium holdout, median clearance
rises 0.103 (UMaze-only) → 0.150 (Large-only) → 0.171 (matched mix) → 0.200 (full
mix). The 0.103 contact signature — seen in Phase 0's unsolved policies, the SB3
oracle, PPO after degrading BC, and single-map BC under transfer — recedes as the
policy becomes more competent. It remains a correlate of incompetence rather than
a proven cause.

**Transfer is improved but not solved.** The best mixture reaches 0.813 on Medium
and 0.628 on Large, against in-distribution 0.969/0.929 and the planner's 1.000.
Three maps of diversity closes roughly half the generalisation gap.

**Large stays harder than Medium**, as everywhere else this week: 0.628 vs 0.813
for the equivalent arm. Consistent with the longer horizon giving errors more room
to compound.

## 4. What this does and does not establish

**Establishes:** with demonstration budget held fixed (indeed reduced), spreading
it across map geometries generalises substantially better than concentrating it on
one. That is section 16's question answered in the direction the brief hoped for,
with a conservative control.

**Does not establish:** that this scales to genuinely novel topology. All four maps
are stock `gymnasium-robotics` layouts of the same family — axis-aligned corridor
mazes on a unit grid, same physics, same observation encoding, same goal
threshold. Section 18's Families B/C/F/G (L-shaped, S-shaped, bottleneck,
multiple-route) and Family E (random connected maps) are *different geometries of
the same kind*, and the planner already generates demonstrations for any of them
without modification. That is the obvious next experiment and it is a data
change, not a code change.

**Caveat on the mixture's in-distribution cost:** these runs were not evaluated on
their own training maps, so it is not yet measured whether a mixture policy pays
for its generality with in-distribution performance. That is one eval sweep away
and should be run before the mixture is called strictly better.

## 5. Reproduction

```bash
python scripts/gen_demos.py --env-id PointMaze_Open-v3 --episodes 1000 --mode expert \
  --out data/demos__PointMaze_Open-v3__expert.npz

python -m bc.train --dataset data/demos__PointMaze_UMaze-v3__expert.npz \
                             data/demos__PointMaze_Open-v3__expert.npz \
                             data/demos__PointMaze_Medium-v3__expert.npz \
  --max-episodes-per 333 --out runs/bcmix__holdLarge_matched__1/model.pt --epochs 60 --seed 1

python scripts/eval_transfer.py --checkpoint runs/bcmix__holdLarge_matched__1/model.pt \
  --env-id PointMaze_Large-v3 --episodes 200
```
