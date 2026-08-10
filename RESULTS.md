# Results

All numbers are `scripts/eval.py`, **deterministic (greedy) policy, 500 episodes, seed 0**,
unless stated otherwise. `optimality` is return normalised by the shortest-path
return achievable from the same start/goal pair, so 1.000 = provably optimal.

Training curves plot the *stochastic* policy and therefore sit below these numbers;
that gap is exploration noise, not a worse policy. See "Reading the figures" below.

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

| seed | return | success (goal reached) | cost | length | optimality |
|---|---|---|---|---|---|
| 1 | 0.086 +/- 0.957 | 58.2% | 0.330 | 8.83 | 0.091 |
| 2 | 0.074 +/- 0.967 | 58.0% | 0.360 | 8.21 | 0.078 |
| 3 | 0.048 +/- 0.967 | 56.6% | 0.360 | 8.67 | 0.050 |

**The one config our PPO does not solve.** It reaches the goal ~57% of the time and
still dies on lava in ~35% of episodes. `explained_variance` peaks at only 0.35 (vs
0.83 on v0) — terminating hazards make returns bimodal (+0.9 or -1.0), which is
intrinsically hard for the critic. This is the natural entry point for PPO-Lagrangian.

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

Related and *not* fixed: `EpisodeCostWrapper` is never applied by `make_vector_env`,
so the logged cost is the final step's cost rather than an episode total. Equivalent
while `hazard_terminates=True` (lava can only be touched once), wrong if that is ever
turned off.

## 6. Known limitation — zero-shot size transfer is impossible

The observation is two flattened one-hot planes, so its dimension is `2 * size**2`:
50 on 5x5, 128 on 8x8. The first layer's shape is baked to the grid size, and a 5x5
checkpoint cannot be loaded into an 8x8 env at all (`RuntimeError: size mismatch`).

PLAN.md's "evaluate generalization to unseen layouts" is still covered — `eval.py`
randomises start/goal every episode, so all 500-episode numbers above are already
layout-generalisation results. But generalisation *across grid sizes* needs a
size-agnostic observation: a CNN over the planes, or relative-coordinate features.

## Reading the figures

`figures/gridnav_ppo_vs_sb3.png` shows our curve plateauing near 0.84 while SB3 sits
at 0.967. That gap is **not** a policy deficiency — it is the stochastic training-time
policy paying for exploration. The greedy policy underneath is optimal (1.000). Either
plot periodic deterministic evaluations or state this in the caption; as drawn, the
figure understates the result.

## Reproducing

    make test                  # 77 tests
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
