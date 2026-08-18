# Results

All numbers are `scripts/eval.py`, **deterministic (greedy) policy, 500 episodes, seed 0**,
unless stated otherwise. `optimality` is return normalised by the shortest-path
return achievable from the same start/goal pair, so 1.000 = provably optimal.

> **CORRECTED after publication.** Two errors in the first version of this file, both found
> while writing `RESULTS_EXPLAINED.md`:
>
> 1. The hazards numbers were measured **without** `--deterministic` (which defaults to
>    false), so they described a sampling policy. The greedy numbers are substantially
>    worse and are what section 3 now reports.
> 2. The gap between our training curve (~0.84) and SB3's (0.967) was attributed to
>    stochastic-vs-greedy evaluation. That was wrong. It is a **logging bug**: ~13% of
>    logged episodes are phantom zero-length records. See section 5.
>
> Evaluation numbers elsewhere in this file were re-verified and are unchanged.
>
> **UPDATE — both remaining defects are now fixed and every figure has been regenerated.**
> `ppo/utils.py` drops zero-length records before logging, `scripts/plot_curves.py` drops
> them when reading CSVs written before that fix, and `EpisodeCostWrapper` is now applied
> by `make_vector_env`. `tests/test_logging.py` (10 tests) pins all three. The runs did not
> need repeating — `episodes.csv` held the raw data. See section 5.

## 1. The gate — CartPole-v1

`make cartpole`, 500k steps, 3 seeds. PLAN.md's hard gate: >=450 on >=2 of 3 seeds.

| seed | mean episodic return (last 10%) | explained_variance (peak) | entropy (end) |
|---|---|---|---|
| 1 | **499.0** | 0.972 | 0.313 |
| 2 | **499.0** | 0.942 | 0.291 |
| 3 | **499.0** | 0.969 | 0.429 |

**PASSED 3/3**, above the known-good `reference/ppo_cleanrl_ref.py` (490 at the same budget).

## 2. GridNav-v0 vs the SB3 oracle

500k steps, 3 seeds each. Figure: `figures/gridnav_ppo_vs_sb3.png`.

| policy | return | success | length | optimality |
|---|---|---|---|---|
| random | 0.177 +/- 0.526 | 34.1% | 16.31 | 0.18 |
| SB3 PPO (oracle) | 0.967 +/- 0.015 | 100% | 3.31 | 1.000 |
| **ours, seed 1** | 0.9669 +/- 0.0147 | 100% | 3.31 | **1.000** |
| **ours, seed 2** | 0.9668 +/- 0.0148 | 100% | 3.32 | **1.000** |
| **ours, seed 3** | 0.9668 +/- 0.0147 | 100% | 3.32 | **1.000** |
| shortest path (ceiling) | 0.967 | 100% | — | 1.000 |

Our PPO matches the oracle and the analytic ceiling exactly, on every seed.
`figures/rollout.png` confirms it visually: every episode walks a shortest path.

## 3. Difficulty ramp

### 8x8 grid (1M steps)

| seed | return | success | length | optimality |
|---|---|---|---|---|
| 1 | 0.899 +/- 0.244 | 96.2% | 6.35 | 0.949 |
| 2 | 0.946 +/- 0.026 | 100% | 5.37 | **1.000** |
| 3 | 0.934 +/- 0.129 | 99.0% | 5.60 | 0.987 |

First config with real seed variance (v0 was identical to 3 decimals across seeds) —
the longer horizon (max_steps 32) and 128-dim observation make it a genuinely harder
optimisation problem.

### Hazards — 8x8, 5 terminating lava tiles, 6 walls (1M steps)

Greedy (deterministic) evaluation:

| seed | return | success (goal reached) | cost | length | optimality |
|---|---|---|---|---|---|
| 1 | -0.0879 +/- 0.9566 | 45.4% | 0.248 | 12.09 | **-0.093** |
| 2 | -0.0792 +/- 0.9560 | 45.8% | 0.242 | 12.19 | **-0.084** |
| 3 | -0.1129 +/- 0.9584 | 44.4% | 0.256 | 12.14 | **-0.119** |

**The one config our PPO does not solve.** Greedily it reaches the goal ~45% of the time
and scores *negative* optimality — worse on average than standing still.

Notably the **sampling** policy does better (~57% success, optimality ~0.06): a greedy
policy that walks into lava does so every time, while sampling occasionally escapes. When
exploration noise is load-bearing for safety, the policy has not learned to avoid hazards.

`explained_variance` peaks at only 0.37 (vs 0.87 on v0) — terminating hazards make returns
bimodal (+0.9 or -1.0), which is intrinsically hard for the critic. This is the natural
entry point for PPO-Lagrangian.

Cost curve: `figures/gridnav_hazards_cost.png` — episode cost falls 0.62 -> 0.33 over
1M steps. Cost is tracked separately from reward, which is what makes the constrained
formulation (max return s.t. E[cost] <= d) available without re-instrumenting anything.

### Moving goal — 5x5, goal takes a random walk every k steps (1M steps)

PLAN.md's two experiments.

**(a) Degradation vs movement rate.** Static-trained policy, evaluated zero-shot:

| goal_move_every | return | success | optimality |
|---|---|---|---|
| 0 (static, control) | 0.9669 +/- 0.0147 | 100% | 1.000 |
| 3 | 0.9652 +/- 0.0162 | 100% | 0.998 |
| 2 | 0.9645 +/- 0.0169 | 100% | — |
| 1 (every step) | 0.4098 +/- 0.5860 | 52.0% | 0.424 |
| 1, random policy | 0.2158 +/- 0.5392 | 37.4% | 0.223 |

Performance is flat down to k=2 and then falls off a cliff at k=1.

**(b) Does a static-goal policy transfer zero-shot to a moving one?**

At k=3, **yes, completely** — and training on it buys literally nothing:

| policy, evaluated at k=3 | optimality |
|---|---|
| static-trained, zero-shot | 0.998 |
| trained at k=3, seeds 1/2/3 | 0.998 / 0.998 / 0.998 |

Identical to four decimal places. `goal_move_every: 3` is saturated, so it cannot
discriminate the two conditions. The experiment only becomes informative at k=1:

| policy, evaluated at k=1 | optimality | success |
|---|---|---|
| random | 0.223 | 37.4% |
| static-trained, zero-shot | 0.424 | 52.0% |
| **trained at k=1**, seeds 1/2/3 | **0.976 / 0.959 / 0.970** | 98.4-99.8% |

So the k=1 collapse is a *policy* limitation, not a task ceiling. The task is nearly
solvable; chasing a fast goal simply has to be learned. The policy does condition on
the goal channel (it re-plans from the current observation each step), which is why
slow drift is free — but greedy re-planning alone is not enough when the goal moves
as fast as the agent.

## 4. Ablation — GAE vs no GAE

`configs/gridnav_gae1.yaml` is v0 with `gae_lambda: 1.0` (Monte-Carlo return-to-go;
`tests/test_gae.py` Case C pins that equivalence). Figure: `figures/ablation_gae.png`.

| | optimality (3 seeds) | explained_variance (peak, 3 seeds) |
|---|---|---|
| lambda=0.95 (GAE) | 1.000 / 1.000 / 1.000 | 0.866 / 0.832 / 0.836 |
| lambda=1.0 (no GAE) | 1.000 / 1.000 / 1.000 | 0.830 / 0.783 / 0.807 |

**Null result on final performance**, and the learning curves are indistinguishable.
GAE does fit the critic consistently better, in the direction the bias/variance
argument predicts, but v0 is solved by ~50k steps — far too early for that to matter.

This is a statement about the task, not about GAE. The ablation should be re-run on
the hazards config, where `explained_variance` tops out at 0.35 and advantage quality
is actually the binding constraint.

## 5. What broke and how it was found

### `is_success` counted lava deaths as successes

`envs/grid_nav.py` computed `terminated` for reaching the goal, then OR-ed hazard
termination into the *same variable*, and passed that to `_get_info` as the success
flag. Every death on lava was logged as a success.

Nothing crashed. All 75 tests passed. The reported hazard success rate was **91.6-92.4%**;
the true goal-reaching rate is **56.6-58.2%**. The tell was arithmetic: 0.918 success
alongside 0.352 cost and 0.057 optimality is incoherent — you cannot reach the goal
92% of the time and capture 6% of the achievable return. `episodes.csv` confirmed it:
33,236 episodes had negative return *and* `is_success=1`.

Fix: capture `reached_goal` before the hazard branch. Covered by
`test_hazard_death_is_not_a_success`, which was mutation-verified — it fails against
the old code and passes against the new.

### The constraint figure had nothing to plot

`ppo/utils.py` wrote episode cost to `episodes.csv` but never to TensorBoard, so
`--metric cost` — PLAN.md's promised constraint deliverable — had no tag to read.
This is checklist item 0 ("check the chart you are relying on actually exists")
recurring in a second form: the first time it was a missing `episodic_return`, this
time a missing `episodic_cost`. Both were silent.

Fixed by logging `charts/episodic_cost` and `charts/is_success` as scalars.

Related, and **now fixed**: `EpisodeCostWrapper` was never applied by `make_vector_env`,
so the logged cost was the final step's cost rather than an episode total. Equivalent
while `hazard_terminates=True` (lava can only be touched once), wrong once that is turned
off. Measured on a 4-hazard non-terminating config, one batch of episode ends gave
accumulated cost `[0 1 4 0]` against final-step cost `[0 0 1 0]` — a factor of four on the
env that crossed four hazards. Covered by `test_two_hazards_without_termination_accumulate_cost_two`
and `test_logger_records_the_episode_total_not_the_final_step`.

Every hazards number in this file predates the wrapper and is unaffected, because all of
them were measured with `hazard_terminates: true`.

## 6. Known limitation — zero-shot size transfer is impossible

The observation is two flattened one-hot planes, so its dimension is `2 * size**2`:
50 on 5x5, 128 on 8x8. The first layer's shape is baked to the grid size, and a 5x5
checkpoint cannot be loaded into an 8x8 env at all (`RuntimeError: size mismatch`).

PLAN.md's "evaluate generalization to unseen layouts" is still covered — `eval.py`
randomises start/goal every episode, so all 500-episode numbers above are already
layout-generalisation results. But generalisation *across grid sizes* needs a
size-agnostic observation: a CNN over the planes, or relative-coordinate features.

## Reading the figures

**All figures were regenerated after the phantom-episode fix and are now correct.**

The earlier versions showed our curve plateauing near 0.84 while SB3 sat at 0.967. That gap
was **a logging bug, not a policy deficiency**: 12.7% of logged v0 episodes (9.9% on
hazards) were phantom records with `episodic_length=0` and `episodic_return=0.0`, emitted
when an episode ends immediately after an `AutoresetMode.SAME_STEP` autoreset. Excluding
them, the same training data averages 0.9728 / 0.9729 / 0.9730 across the three seeds —
matching the evaluated policy (0.9669) instead of contradicting it.

The phantoms existed only in the logging path, so PPO never trained on them and no
evaluation number was ever affected. What was affected was every figure, and asymmetrically:
SB3's curve uses its own bookkeeping, so the comparison figure understated one series and
not the other.

Per-seed phantom rates and their effect on the last 2000 training episodes:

| run | records | phantom | mean return, logged | mean return, real |
|---|---|---|---|---|
| v0 seed 1 | 136,297 | 12.7% | 0.8375 | **0.9728** |
| v0 seed 2 | 136,878 | 12.7% | 0.8322 | **0.9729** |
| v0 seed 3 | 136,771 | 12.8% | 0.8329 | **0.9730** |
| hazards seed 1 | 92,329 | 9.9% | 0.1749 | **0.1949** |
| hazards seed 2 | 88,363 | 9.8% | 0.1722 | **0.1862** |
| hazards seed 3 | 91,706 | 9.9% | 0.1430 | **0.1679** |

Success rate on hazards was also inflated, since phantoms carry `is_success=1`
(0.585–0.601 logged vs 0.625–0.634 real).

## Reproducing

    make test                  # 85 tests
    make cartpole              # the gate, 3 seeds
    make gridnav               # v0, 3 seeds
    make sb3                   # oracle, 3 seeds
    make baseline              # random reference
    make plot                  # the headline figure

    python -m ppo.train --config configs/gridnav_hazards.yaml --seed 1
    python -m ppo.train --config configs/gridnav_moving_goal_fast.yaml --seed 1
    python -m ppo.train --config configs/gridnav_gae1.yaml --seed 1

Superseded runs (pre-fix hazards, the 200k SB3 oracle, one interrupted run) are kept
in `runs/archive/` rather than deleted.
