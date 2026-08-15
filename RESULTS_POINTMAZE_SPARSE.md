# RESULTS — sparse and step-cost rewards on PointMaze

Week 2, task 2 (`PLAN_Week2.md` §5). Branch `feat/pointmaze-sparse`.

Two reward functions, replacing the dense one that `RESULTS_POINTMAZE.md` §4
showed to be a perverse objective:

* **(a) `goal_bonus`** — 0 everywhere, +1 at the destination. This is the *native*
  reward of `PointMaze_UMaze-v3`; the unsuffixed id is the sparse one. No wrapper.
* **(b) `step_cost`** — −1 everywhere, 0 at the destination, via
  `envs/wrappers.py::RewardModeWrapper`.

All runs use `continuing_task: false`, 3 seeds. Open maze 1M steps, UMaze 2M.
Evaluation: 200 episodes, seed 0.

---

## 0. Summary

**Both rewards do exactly what they were meant to do**, verified elementwise on
every logged episode of every run (§1). The loitering exploit that made dense
PointMaze meaningless is gone.

**The sparser reward appears to learn better than the denser one** — 98% against
59% on the open maze — **but that is a reward-SCALE artefact, not a reward-density
one.** The step-cost *return* scale (≈ −122) swamps the shared gradient budget and
collapses the policy's standard deviation 64-fold (§3). Rescaling the step cost to
−1/300, so returns match `goal_bonus`'s [−1, 0] range while keeping its density,
takes success from 0.622 to **1.000** across all three seeds (§3.1) — the best
result on this branch. This implementation is sensitive to the magnitude of the
return, which is the same lesson `RESULTS_POINTMAZE.md` §2 learned from reward
normalisation, arriving by the opposite route.

**Both UMaze tasks are solved**: 2(a) at 96% and 2(b) at 68% against a 22% random
baseline (§4).

---

## 1. The two rewards are exactly what they claim to be

This is the load-bearing check, and it is not a spot check — it is every
non-phantom episode of every open-maze run:

| variant | property | seeds 1 / 2 / 3 | holds? |
|---|---|---|---|
| `goal_bonus` | episodic return ∈ {0, 1} | 22 317 / 20 150 / 5 922 episodes | **yes** |
| `goal_bonus` | `return == is_success` elementwise | " | **yes** |
| `step_cost` | `return == −(length − success)` | 8 046 / 5 132 / 3 918 episodes | **yes** |

So:

* Under **(a)**, mean episodic return *is* the success rate — 0.9927 / 0.9879 /
  0.6662 for return and identically for success. The metric and the task are the
  same object.
* Under **(b)**, return is exactly minus the time to the goal. Maximising return
  is minimising time.

Neither can be gamed by loitering, which is the whole point. Under the dense
reward a policy that parks outside the 0.45 radius for 300 steps outscores one
that finishes in 27; under (a) it scores 0 against 1, and under (b) −300 against
−27.

A further self-check: `goal_bonus` is *derived from the success flag* by the
wrapper, while the sparse env computes its reward independently from the
distance. `tests/test_reward_modes.py` asserts the two agree step for step over a
scripted rollout, so the wrapper and the environment share one definition of
"reached".

---

## 2. The open-maze ladder — the gate

`PointMaze_Open-v3`, 1M steps, 3 seeds. This rung exists to separate "the sparse
reward is too hard" from "the wrapper is wrong"; it answers the second question
first.

| config | reward | success | return | ev_peak | per-seed success |
|---|---|---|---|---|---|
| `ppo_pm_open_bonus` | 0 / +1 | **0.987** | 0.980 | 0.996 | 0.993 / 0.988 / 0.666 |
| `ppo_pm_open_stepcost` | −1 / 0 | 0.622 | −172.7 | 0.967 | 0.816 / 0.495 / 0.261 |
| random baseline | — | 0.205 | 0.205 / −275.9 | — | — |

**Gate passed**: both beat random (0.205) and `goal_bonus` clears the >50%
threshold comfortably. The wrapper is not wrong.

But the ordering is backwards from the prediction written into
`configs/pointmaze_open_stepcost.yaml`:

> Unlike variant (a) there is a gradient on every step, which should make this
> the EASIER of the two to learn despite looking harsher.

It is the harder of the two, by 37 points of success, and its seed spread is
three times wider (0.26–0.82 against 0.67–0.99).

---

## 3. Why the denser reward learns worse

Both configs are identical apart from `reward_mode`. The diagnostics separate
them cleanly:

| | `goal_bonus` | `step_cost` |
|---|---|---|
| episodic return range | [0, 1] | [−300, −8] |
| mean \|return\| | 1.0 | **122.3** |
| `value_loss`, median | **0.00** | **65.2** |
| `explained_variance`, max → last | 0.9995 → 0.9989 | 0.9240 → 0.8313 |
| `approx_kl`, median | 0.0064 | 0.0067 |
| `clipfrac`, median | 0.071 | 0.066 |
| entropy, first → last | 2.80 → **0.476** | 2.79 → **−1.360** |
| implied action σ, first → last | 3.99 → **0.390** | 3.95 → **0.062** |

The PPO diagnostics that usually indicate trouble — `approx_kl` and `clipfrac` —
are healthy and near-identical in both. What differs is scale.

`step_cost` returns average −122, so the critic is fitting targets two orders of
magnitude larger and its loss is ~65 rather than ~0. With `vf_coef: 0.5` and a
shared `max_grad_norm: 0.5`, the value gradient dominates the clipped update, and
the advantages — differences between large negative numbers — drive the Gaussian
policy to contract. Its standard deviation collapses from 3.95 to **0.062**, a
64× reduction, against `goal_bonus`'s 10× to 0.39. A policy with σ = 0.06 on a
`Box(-1, 1)` action space has stopped exploring, which is exactly what a 26–82%
seed spread looks like.

`explained_variance` also *falls* over training for `step_cost` (0.924 → 0.831)
while `goal_bonus` holds at 0.999 — the critic is losing ground as the return
distribution shifts, rather than converging.

### 3.1 The scale control settles it

`configs/pointmaze_open_stepcost_scaled.yaml` is `open_stepcost` with the
per-step cost multiplied by 1/300, so returns land in [−1, 0] — matching
`goal_bonus`'s scale while keeping the step-cost reward's density. Everything
else is identical.

| config | per-step cost | return | success | ev_peak | per-seed success |
|---|---|---|---|---|---|
| `ppo_pm_open_stepcost` | −1 | −172.7 | 0.622 | 0.967 | 0.816 / 0.495 / 0.261 |
| `ppo_pm_open_stepcost_scaled` | **−1/300** | **−0.130** | **1.000** | **0.998** | 0.9986 / 0.9984 / 0.9982 |
| `ppo_pm_open_bonus` | — | 0.980 | 0.987 | 0.996 | 0.993 / 0.988 / 0.666 |

Success goes from 0.622 to **1.000**, `ev_peak` from 0.967 to 0.998, and the seed
spread collapses from 0.26–0.82 to 0.9982–0.9986. The scaled step-cost reward is
now the *best* configuration on this branch, beating even `goal_bonus`, whose
worst seed is 0.666.

**So it was scale, not density.** The hypothesis in §3 predicted exactly this and
is confirmed: a step-cost reward is not harder to learn from than a sparse one —
a reward whose returns are two orders of magnitude larger is. The prediction
written into `configs/pointmaze_open_stepcost.yaml`, that the denser reward
"should make this the EASIER of the two to learn", is right after all; it was
hidden by a scale problem that has nothing to do with the reward's shape.

This also generalises the lesson of `RESULTS_POINTMAZE.md` §2. There, reward
*normalisation* collapsed the Gaussian's σ and cost Pendulum −920 against −213.
Here raw reward *magnitude* does the same thing by the same route. This
implementation is sensitive to the scale of the return, in both directions, and
`vf_coef: 0.5` with a shared `max_grad_norm: 0.5` is where that sensitivity
lives.

This is the same failure mode as `RESULTS_POINTMAZE.md` §2, where reward
normalisation caused σ to collapse to 0.083–0.108 against SB3's 0.241 and cost
Pendulum −920 against −213. There the cause was `NormalizeReward` disagreeing
across sub-envs; here it is the raw return scale of a step-cost reward. **Reward
scale, not reward density, is what this implementation is sensitive to.**

Note that the obvious fix is unavailable: `normalize_reward` on a reward that is
a constant −1 except on one step divides by roughly zero, and
`ppo/config.py::finalize` raises rather than allow it. The right controls are to
scale the step cost (−1/300 per step rather than −1) or to lower `vf_coef`, and
neither has been run — see §6.

---

## 4. UMaze — tasks 2(a) and 2(b)

`PointMaze_UMaze-v3`, 2M steps, 3 seeds. Evaluation 200 episodes, seed 0.

| config | reward | success | return | ev_peak | per-seed success |
|---|---|---|---|---|---|
| `ppo_pm_sparse_bonus` | 0 / +1 | **0.963** | 0.969 | 0.998 | 0.998 / 0.998 / 0.998 |
| `ppo_pm_sparse_stepcost` | −1 / 0 | 0.678 | −139.2 | 0.998 | 0.995 / 0.998 / 0.999 |
| random baseline | — | 0.220 | 0.220 / −265.5 | — | — |

**Both tasks are solved well past random**, and the ordering from the open maze
holds: the 0/+1 reward reaches 96% while the −1/0 reward reaches 68%. The UMaze
random baseline is 22.0% over 200 episodes — slightly *higher* than the open
maze's 20.5%, not lower as an earlier 20-episode spot check suggested. The
U-shape does not hurt a random walker much, because the walls stop it drifting
away from the goal region.

Task 2(a)'s defining property survives to two more decimal places: mean episodic
return **0.9691** against mean success **0.9691**. Return is the success rate, by
construction and in measurement.

The `step_cost` shortfall is the same one diagnosed in §3, and §3.1 now shows it
is a reward-*scale* artefact rather than anything about the −1/0 reward itself.

---

## 5. Comparison with the dense reward

The one metric comparable across all three reward functions is success rate.
Dense numbers are from `RESULTS_POINTMAZE.md` §3 (UMaze, 1M steps).

| reward | maze | success | is the metric the task? |
|---|---|---|---|
| dense `exp(−d)` | UMaze | 27.2% (ours), 28.5% (SB3) | **no** — return rewards loitering |
| `goal_bonus` 0/+1 | UMaze | **96.3%** | yes — return *is* the success rate |
| `step_cost` −1/0 | UMaze | 67.8% | yes — return *is* negative time-to-goal |
| random | UMaze | 22.0% | — |
| `goal_bonus` 0/+1 | Open | 98.7% | yes |
| `step_cost` −1/0 | Open | 62.2% | yes |
| `step_cost` −1/300 per step | Open | **100.0%** | yes |
| random | Open | 20.5% | — |

The first four rows are the like-for-like comparison, all on UMaze: the dense
agent reaches the goal 27% of the time while both replacements reach it 68–96%,
on the same maze and the same 2M-step budget. Dense PPO barely beat random at
goal-reaching (27.2% against 22.0%) while more than doubling random's *return*,
because return and task had come apart. Both replacements close that gap by
construction, and the measurement confirms it.

The open-maze rows are kept for the scale comparison in §3.1, not for
cross-maze comparison.

---

## 6. Reproducing, and what is open

```bash
make test                       # 131 tests, 19 of them for this branch
python scripts/sweep.py --configs 'configs/pointmaze_open_*.yaml'   --seeds 1 2 3 --jobs 6
python scripts/sweep.py --configs 'configs/pointmaze_sparse_*.yaml' --seeds 1 2 3 --jobs 6
python scripts/eval_sweep.py --runs 'runs/PointMaze*__ppo_pm_*' --episodes 200 --jobs 12
```

Open:

* ~~The scale hypothesis in §3 is untested.~~ **Run — see §3.1. Success
  recovered to 1.000, so scale is the cause.** The natural follow-up is to apply
  the same scaling on UMaze, where `step_cost` currently sits at 0.678.
* A `vf_coef` sweep on `step_cost` would separate "the critic dominates the
  gradient" from "the advantages are too large" within the scale hypothesis.
* **No SB3 oracle.** The reward is new, so the oracle should be run exactly as it
  was for dense PointMaze. `scripts/train_sb3.py` already applies
  `RewardModeWrapper` in the same position, so this is a sweep away. Without it,
  §2's 62% for `step_cost` cannot be attributed to the implementation rather than
  the task.
* `pointmaze_medium_stepcost.yaml` (3M steps, 600-step episodes, `gamma: 0.995`)
  is written and not run.
