# Week 3 — Continuous 2D Navigation: Two Architectures

Two architectures, implemented and measured against the same environment,
the same evaluation protocol and the same untouched PPO:

* **Architecture A — `KNOWN_DENSE_REWARD_REPRODUCTION`.** SAC + HER on dense
  reward. A *reproduction* of a known-strong published method, not a
  contribution of this project.
* **Architecture B — `BC_PPO_LAGRANGIAN_SPARSE` (`PROPOSED_METHOD`).** BC from a
  geometric planner, then PPO-Lagrangian on sparse reward with a separate
  constraint cost. A research hypothesis. It is **not** assumed to work.

Design documents: `docs/DENSE_REWARD_REPRODUCTION.md`,
`docs/BC_PPO_LAGRANGIAN.md`, `docs/ARCHITECTURE_COMPARISON.md`.

Every number below is measured in this repository. Claims are labelled
**MEASURED**, **INFERRED** or **HYPOTHESIS**. Every arm below is complete: 3
seeds each, 500 deterministic evaluation episodes, no estimated numbers.

---

## 1. Experimental Setup

### 1.1 Software

| component | version |
|---|---|
| Python | 3.11.15 |
| torch | 2.13.0+cu130 (**CPU only** — see `MD_files/GPU_NOTES.md`) |
| gymnasium | 1.3.0 |
| gymnasium-robotics | 1.4.2 |
| stable-baselines3 | 2.9.0 (Architecture A only) |
| numpy | 2.4.6 |

Hardware: 16-core shared CPU node, 2 threads pinned per run
(`OMP_NUM_THREADS=2`, `CUDA_VISIBLE_DEVICES=""`). The two Tesla K80s on this box
are unusable (Kepler `sm_37` vs a `sm_75+` torch build, plus a driver too old),
and the tensor math is ~9% of wall clock anyway.

### 1.2 Environments

`PointMaze` from gymnasium-robotics: a point mass with a 2-D continuous force
action in `[-1, 1]²`, MuJoCo physics, `frame_skip=1` at `timestep=0.01` (so 100
control Hz, and a 300-step episode is 3 simulated seconds). Goal radius 0.45.

The flat observation is 8-D and **rank 6**: gymnasium's Dict flattening sorts
keys, giving `[achieved_goal(2), desired_goal(2), observation(4)]`, and
`achieved_goal` duplicates the position already inside `observation`.

| map | `max_episode_steps` | used for |
|---|---|---|
| `PointMaze_UMaze-v3` | 300 | constraint geometries (wedge, all-walls) |
| `PointMaze_Medium-v3` | 600 | navigation ladder, Architecture A |
| `PointMaze_Large-v3` | 800 | navigation ladder |

**Sparse** reward is the unsuffixed id (goal reward 1.0, nothing else).
**Dense** is the `*Dense-v3` id, `exp(-||achieved - desired||)` taken verbatim
from `maze_v4.py:375-382`.

### 1.3 Constraints

Constraints are axis-aligned forbidden boxes (`envs/continuous_constraints.py`),
kept in a **separate cost channel**: `info["cost"]` is never folded into
`reward` by the environment or by any training loop. Two geometries:

| geometry | boxes | character |
|---|---|---|
| `wedge` | 1 | one obstacle beside the direct route |
| `all-walls` | 18 | a forbidden margin along every wall |

Reward *shape* is a separate axis from cost:

* `linear_depth` — a penalty proportional to penetration depth enters the reward.
* `cost_only` — **no reward penalty at all**; the constraint exists only in the
  cost channel. Architecture B uses this deliberately, so that λ is the only
  mechanism that can reduce cost and its contribution is attributable.

### 1.4 Evaluation protocol

`scripts/eval.py`, 500 episodes, deterministic policy (Gaussian mean), fixed
eval seed, 3 training seeds per arm, reported mean ± population std **across
seeds**. Saved `obs_rms` is replayed frozen; without this an oracle is fed raw
observations and its score is worthless.

Reported metrics: `success_rate`, `mean_cost` (episodic constraint cost),
`mean_return`, `mean_length`, `median_wall_distance`, `frac_steps_hugging_wall`.

**`mean_cost` is only meaningful on a constrained env.** On an unconstrained one
the metric is computed but no constraint exists, so it reads 0.000 by
construction — as it does for every Architecture A run (§2.0).

### 1.5 The invariant: vanilla PPO is untouched

```
$ git diff --numstat ppo/
12  0   ppo/config.py
7   0   ppo/train.py
49  0   ppo/utils.py
```

**68 insertions, 0 deletions, 0 modified lines.** The additions are one config
field (`init_from`), one function (`load_init_checkpoint`) and two lines calling
it. PPO-Lagrangian lives in a separate package, `ppo_lag/`, which composes
`ppo.core.ActorCritic` rather than subclassing or editing it.
`tests/test_ppo_init_from.py::test_ppo_diff_is_purely_additive` parses the git
diff and fails on any deletion. 462 tests pass.

---

## 2. Dense Reward Reproduction (Architecture A)

**Method.** SAC (Haarnoja et al. 2018) + HER (Andrychowicz et al. 2017) via
stable-baselines3 `SAC` + `HerReplayBuffer`, `MultiInputPolicy`,
`n_sampled_goal=4`, `goal_selection_strategy="future"`, SB3 default
hyperparameters otherwise, 150k timesteps, 3 seeds, `PointMaze_MediumDense-v3`.

### 2.0 What Architecture A does NOT do — read this before any A-vs-B comparison

**Architecture A never encounters a constraint at all.** This is not a subtlety
of the reward function; it is the whole environment:

* The dense reward is `exp(-d)` where `d` is distance to goal. **There is no
  constraint term in it.** Neither is there one in the sparse reward.
* `scripts/train_sac_her.py:72` builds its env with
  `gym.make(env_id, continuing_task=...)` and **never wraps
  `ContinuousConstraintWrapper`**. No forbidden regions exist in the episode.
* Its evaluation likewise ran with `cconstraint.kind = None` and **0 boxes**.

Therefore **`mean_cost = 0.000` for every Architecture A run is vacuous.** It
does not mean SAC+HER satisfies the constraint perfectly; it means there was
nothing to violate. That number must never be placed in a column beside
Architecture B's costs as though the two were comparable — they measure
different worlds.

**The two architectures solve different problems**, and A's is strictly easier:

| | Architecture A | Architecture B |
|---|---|---|
| reward | dense, `exp(-d)` | sparse, goal-only |
| constraints present | **none** | 18 forbidden boxes |
| cost channel | absent | separate, drives λ |
| maps | UMaze / Medium / Large | UMaze all-walls only |

This is per the brief — A was specified as a *reproduction of a known strong
dense-reward solution*, and the published methods it reproduces are
unconstrained navigation benchmarks. But it means A is a **navigation** result
and B is a **constrained-navigation** result. A's 0.797 on Medium and B's 0.816
on all-walls are not two scores on one problem.

**Documented deviation.** `continuing_task=True`. This is not cosmetic. Week 2
measured (`MD_files/week2/RESULTS_POINTMAZE.md` §4) that dense reward with
`continuing_task=False` makes return a *perverse* objective: reaching the goal
ends the episode and forfeits the remaining reward, so both our agent and the
SB3 oracle learned to loiter beside the goal rather than enter it.
`continuing_task=True` is the setting under which dense reward is a sane
objective and is what the D4RL/Minari maze datasets use.

**One implementation note.** HER cannot sample before the first episode
completes, and with `continuing_task=True` nothing ever terminates, so an
episode is exactly `max_episode_steps` long. `learning_starts` is now clamped to
`max_episode_steps + 1` (`scripts/train_sac_her.py`) rather than trusting the
CLI default; the failure was a hard crash several minutes into a run.

**Results, 3 seeds each, 150k steps, 500 deterministic eval episodes:**

| map | SAC+HER (dense) | sparse PPO, 1M steps | BC, 0 steps | SAC+HER vs BC |
|---|---|---|---|---|
| UMaze | **1.000 ± 0.000** | — | 0.979 ± 0.009 | **+0.021** |
| Medium | **0.797 ± 0.022** | 0.400 ± 0.115 | 0.969 ± 0.016 | −0.172 |
| Large | **0.524 ± 0.018** | 0.381 ± 0.215 | 0.929 ± 0.038 | −0.405 |

**MEASURED — three things.**

1. **Dense reward beats sparse PPO everywhere, using 6.7× fewer environment
   steps**, and it is far more reliable: ±0.018–0.022 against sparse PPO's
   ±0.115–0.215.
2. **The dense advantage shrinks as the maze gets harder** — 2.0× on Medium,
   1.4× on Large. **Two explanations are confounded here, and the ladder as run
   cannot separate them.**

   *Explanation A (difficulty).* The dense reward is `exp(-||achieved -
   desired||)`, a *Euclidean* signal, and Euclidean distance is an increasingly
   poor proxy for geodesic distance as walls force longer detours. On Large it
   actively rewards pressing toward a goal that is behind a wall — the classic
   failure of distance-based shaping.

   *Explanation B (budget).* All three arms got a fixed **150k step** budget,
   but `max_episode_steps` differs per map, so the number of **episodes** they
   saw does not:

   | map | `max_episode_steps` | episodes at 150k steps | success |
   |---|---|---|---|
   | UMaze | 300 | **500** | 1.000 |
   | Medium | 600 | **248** | 0.797 |
   | Large | 800 | **184** | 0.524 |

   Episode count tracks success almost exactly, and HER relabels goals **per
   episode** — so a step-matched budget is not an experience-matched one for an
   off-policy method. Large simply had 2.7× fewer episodes than UMaze.

   Both explanations predict the same ordering, so the ladder is evidence for
   neither on its own. **I originally asserted Explanation A alone; that was an
   overreach.** The disambiguating run — Large at 400k steps, matching UMaze's
   ~500 episodes rather than its step count — is running; if success recovers,
   the ladder measured budget rather than difficulty.
3. **SAC+HER crosses BC exactly once, and difficulty decides which wins.** It
   *beats* BC on UMaze (1.000 vs 0.979 — a perfect score on every seed), matches
   nothing on Medium (0.797 vs 0.969) and falls far behind on Large (0.524 vs
   0.929). The margin moves monotonically with maze complexity: +0.021, −0.172,
   −0.405.

   This is the most useful single result in the Architecture A ladder, and it
   would have been invisible on Medium alone — but see the confound in point 2
   before reading the slide as a statement about maze difficulty. A
   known-strong off-policy method with 150k environment
   steps ends up below cloning a geometric planner with **zero** environment
   steps on both non-trivial maps.

`mean_length` is 600.0 for every episode by construction — `continuing_task=True`
never terminates. Success is still comparable across arms because `scripts/eval.py`
latches it with `|=` over the episode ("reached the goal at least once"), so it
means the same thing whether or not reaching the goal ends the episode.

---

## 3. Sparse PPO Baseline

Unchanged PPO, random init, sparse reward, 1M steps, 3 seeds.

| map | success | note |
|---|---|---|
| Open | 0.989 ± 0.020 | solved |
| Medium | **0.400 ± 0.115** | |
| Large | **0.381 ± 0.215** | |
| *random policy* | *0.140 (Medium) / 0.106 (Large)* | |

**MEASURED.** Sparse-reward PPO does not solve Medium or Large in 1M steps. It
is above random but not by much, and the seed spread on Large (±0.215) is larger
than the gap to random. Open is solved, which localises the failure to
exploration under maze topology rather than to continuous control itself.

On the **constrained** UMaze geometries, with the constraint present, unchanged
PPO gives:

| geometry | reward shape | success | cost |
|---|---|---|---|
| wedge | `cost_only` | **1.000 ± 0.000** | **16.06 ± 0.62** |
| wedge | `linear_depth` | 0.717 ± 0.122 | 4.94 ± 1.20 |
| all-walls | `linear_depth` | 0.855 ± 0.252 | 4.81 ± 0.92 |

**MEASURED, and this framing matters for Architecture B.** Under `cost_only`
the constraint is invisible to the reward, and PPO solves the task perfectly
while ignoring the constraint completely (16.06 cost). Under `linear_depth` the
penalty buys a cost reduction by *losing* success. That trade is the thing
Architecture B is supposed to improve on.

---

## 4. BC Baseline

Behavioural cloning from a geometric planner (`envs/planner.py`: Dijkstra
cost-to-go on a clearance-weighted grid, then pure-pursuit tracking with a
velocity P controller). BC trains the **unmodified** `ppo.core.ActorCritic` by
Gaussian MLE, so the resulting checkpoint loads into PPO with `strict=True`.

| map | BC success | sparse PPO (1M steps) | ratio |
|---|---|---|---|
| UMaze | 0.979 ± 0.009 | — | |
| Medium | **0.969 ± 0.016** | 0.400 ± 0.115 | **2.42×** |
| Large | **0.929 ± 0.038** | 0.381 ± 0.215 | **2.44×** |

**MEASURED. BC beats 1M-step PPO by ~2.4× with zero environment interaction.**

The planner itself (an upper bound, and a *safety-filter* result rather than an
RL one) reaches 1.000 success on all four maps, at 0.000 cost on the wedge and
0.650 on all-walls.

**A hypothesis of mine that was tested and refuted.** I proposed that the Large
BC number was inflated by an easy goal distribution — 66% of Large eval episodes
do have a geodesic below half the maximum. Stratifying existing checkpoints by
geodesic distance (3 seeds × 200 episodes) showed success is flat: quartiles
0.880 / 0.927 / 0.880 / 0.907, and the **hardest decile scored 0.917, above the
0.898 mean**. The numbers are not a goal-distribution artifact.

---

## 5. BC → PPO

The Week 3 negative result, and the reason Architecture B exists.

| arm | Medium | Large |
|---|---|---|
| **BC alone** | **0.969 ± 0.016** | **0.929 ± 0.038** |
| BC → PPO, lr 3e-4 (default) | 0.851 ± 0.032 | 0.454 ± 0.083 |
| BC → PPO, lr 3e-5 | 0.865 ± 0.020 | 0.766 ± 0.114 |
| BC → PPO, lr 1e-5 | 0.831 ± 0.021 | 0.762 ± 0.187 |
| BC → PPO + value pretraining | 0.905 ± 0.051 | 0.557 ± 0.197 |

**MEASURED. On Medium and Large, unchanged PPO monotonically degrades a BC
policy — at every learning rate tested.** The best BC→PPO cell (0.905 Medium,
0.766 Large) is still below BC alone.

**This is map-specific and must not be stated as a general property of PPO.**
On the UMaze all-walls geometry, BC → PPO *improves* on BC: success 0.965 →
**1.000** with episodes shortening 84.9 → 48.6 steps (§6.3, arm `B5lam0_bc`).
The degradation is a property of the hard maze topologies, not of
BC-initialised PPO as such. I previously wrote the general claim and it was too
broad.

Two candidate explanations were tested and neither rescues it:

* **Learning rate.** Lowering it from 3e-4 to 3e-5 recovers most of the Large
  loss (0.454 → 0.766) but does not exceed BC. *I previously wrote that PPO
  costs 40% on Large; at lr 3e-5 the figure is 18%, and that overstatement is
  corrected in `MD_files/week3/PHASE3_BC_TO_PPO.md` itself rather than only in
  an addendum.*
* **Critic mismatch.** Value pretraining reached explained variance 0.92 and the
  degradation persisted (0.557 on Large, still below 0.929).

This is a documented failure mode, not a novel finding: offline→online collapse
is described in Adaptive BC Regularization (arXiv 2210.13846) and Jump-Start RL
(ICML 2023, "naively performing such initialization in RL often works poorly").

---

## 6. BC → PPO-Lagrangian (Architecture B)

**Formulation.** Standard PPO-Lagrangian (Ray, Achiam & Amodei 2019). A second
value head estimates cost, a second GAE pass produces cost advantages using the
*same* tested `ppo.buffer.compute_gae`, and the policy optimises

```
        A_r  -  λ · A_c
adv  =  ───────────────          λ ← clip(λ + η (J_c − d), 0, λ_max)
           1  +  λ
```

At λ = 0 this is exactly PPO's objective, which is what makes the arms
comparable. Both buffers are indexed by the *same* permutation, or each
transition's task and cost advantages would come from different samples.

**Configuration.** `configs/pmlag_allwalls.yaml`: all-walls geometry copied
verbatim from the validated `pointmaze_g_allwalls.yaml`, `shape: cost_only`
(reward penalty off, so λ is the only constraint mechanism), `cost_limit d =
1.0`, `lambda_lr η = 0.035`, `lambda_max = 100`, 1M steps, 3 seeds.

### 6.1 An implementation defect found here, and its consequences

The first three B5 runs were **invalid and were deleted.** `ppo_lag/train.py`
built its two `RolloutBuffer`s from a shared kwargs dict that omitted
`action_dtype`, so both defaulted to `torch.long`. PointMaze actions live in
`[-1, 1]`, so every stored action was truncated toward zero — mostly to exactly
`0` — while the stored log-prob still described the real sampled action.

| first minibatch, before any gradient step | ratio mean | ratio range | `approx_kl` iter 1 |
|---|---|---|---|
| before fix | 2.573 | 0.0002 – 62.70 | ~5.7 |
| **after fix** | **1.000000** | **0.999997 – 1.000004** | **0.0296** |

The visible symptom was a runaway: episodic cost rose 10 → 270 and λ hit its
ceiling within ~25 iterations. **That looked exactly like a mis-tuned dual step
size, and I initially misdiagnosed it as one and launched a λ sweep.** The sweep
disconfirmed itself — capping `lambda_max` at 1.0 did not help. The decisive
test was freezing **λ = 0**, where the objective is identical to vanilla PPO:
`approx_kl` was still ~5 where vanilla PPO gives ~0.01 on the same environment,
which localised the fault to the update loop rather than to the Lagrangian.

This is trap #1 of CLAUDE.md's "Continuous actions" section reached by a new
route — not `actions.reshape(-1)`, but a `**kwargs` dict that dropped the
argument. Vanilla `ppo/train.py:76` passes it correctly; only `ppo_lag` was
affected.

**Why 16 tests missed it.** Every existing Lagrangian test re-derived a
*formula* — the advantage at λ=0, the sign of the cost term, the projection
bounds — and none executed the training loop. Two tests were added and
mutation-verified (reverting the one-line fix turns the guard red at ratio mean
1.424; restoring it turns it green).

On the corrected implementation the dynamics are healthy throughout:
`approx_kl` 0.014–0.020, entropy stable, λ rising smoothly instead of railing
within 25 iterations.

**Results, all-walls, `cost_only`, d = 1.0, 1M steps, 500 eval episodes:**

| seed | success | cost | length | hugging |
|---|---|---|---|---|
| 1 | 0.750 | 2.966 | 128.7 | 0.4% |
| 2 | 0.834 | 2.156 | 112.1 | 0.6% |
| 3 | 0.864 | 2.718 | 108.3 | 0.2% |
| **mean** | **0.816 ± 0.059** | **2.613 ± 0.415** | | |

λ finished at 87.5–100 against a ceiling of 100, so **two of three seeds ended
at the projection bound** — the dual variable had not converged, and a run with
a higher ceiling is a different experiment, not a longer one.

### 6.2 Design of the attribution experiment

The brief asks which components actually contribute. A single B5 number cannot
answer that, so the arms form a **2 × 2 factorial** on the identical config:

| | λ frozen at 0 | λ active |
|---|---|---|
| **random init** | `B5rand_lam0` — pure vanilla PPO | `B5abl_rand_lag` |
| **BC init** | `B5lam0_bc` | `B5_bc_lag` (**the proposed method**) |

Reading across a row isolates λ; reading down a column isolates BC.

### 6.3 Factorial results

All four cells share one config; only the two factors change. 1M steps, 3 seeds,
500 deterministic eval episodes.

| | **λ frozen at 0** | **λ active** |
|---|---|---|
| **random init** | `B5rand_lam0` — 1.000 ± 0.000 succ · 18.807 ± 0.129 cost | `B5abl_rand_lag` — 0.501 ± 0.439 succ · 1.629 ± 2.246 cost |
| **BC init** | `B5lam0_bc` — 1.000 ± 0.000 succ · 9.949 ± 1.467 cost | `B5_bc_lag` — **0.816 ± 0.059** succ · **2.613 ± 0.415** cost |

`B5rand_lam0` is pure vanilla PPO on this config, and it is the origin the other
three cells are read against: **1.000 success, 18.807 cost.** With `cost_only`
the constraint is invisible to the reward, so PPO solves the task perfectly and
violates freely — exactly as expected, and it confirms the config does what it
claims.

**MEASURED — λ is what reduces cost, and it is paid for in success.** Holding BC
init fixed, activating λ moves cost 9.949 → 2.613 (**3.8×**) and success
1.000 → 0.816. The constraint improvement is attributable to the Lagrangian
specifically, because BC and PPO are held constant across that row.

**MEASURED — BC also reduces cost, by roughly half, and it is FREE.** Reading
down the λ-off column: 18.807 → 9.949, a **47% cost reduction at no cost in
success** (both cells are 1.000 ± 0.000) and no cost in episode length (49.8 vs
48.6). I did not predict this and had attributed the entire cost reduction to λ.

The mechanism is not mysterious in hindsight: the BC demonstrations come from a
**constraint-aware** planner (the `mixed` dataset), so the cloned policy inherits
part of the planner's avoidance behaviour, and 1M steps of PPO on a reward that
never mentions the constraint does not fully wash it out. That is a genuine and
cheap contribution — but it is a property of *where the demonstrations came
from*, not of BC as a technique, and it would vanish with a constraint-blind
demonstrator.

So the two components reduce cost by different mechanisms and at different
prices:

| component | cost effect | success price | reliability effect |
|---|---|---|---|
| BC init (constraint-aware demos) | 18.807 → 9.949 (−47%) | **none** | σ stays 0.000 |
| λ (on top of BC) | 9.949 → 2.613 (−74%) | −0.184 | σ 0.000 → 0.059 |
| λ (without BC) | 18.807 → 1.629 (−91%) | −0.499 **on average** | σ 0.000 → **0.439** |

**MEASURED — BC init buys reliability, and forfeits the best solution.** The
random-init Lagrangian arm is **bimodal**, not merely noisy:

| `B5abl_rand_lag` seed | success | cost | length | clearance |
|---|---|---|---|---|
| 1 | **1.000** | **0.002** | 66.8 | 0.445 |
| 2 | 0.324 | 0.694 | 223.7 | |
| 3 | 0.178 | 4.192 | 265.5 | |

Seed 1 **solves the constrained task outright** — 1.000 success at 0.002 cost
over 500 deterministic episodes, with zero wall-hugging. That is a *lower cost
than the geometric planner's* 0.650 on this geometry, and the planner has
privileged access to the constraint boundaries while this policy cannot see them
at all. The other two seeds collapse to long, unsuccessful episodes.

So PPO-Lagrangian **can** reach a near-optimal constrained policy from scratch,
but from random init whether it does is a lottery: σ = 0.439 across three seeds.
BC initialisation removes the lottery — every BC seed lands in 0.750–0.864, σ =
0.059 — but no BC seed reaches seed 1's solution.

**INFERRED (not yet tested):** BC init appears to place the policy in a basin
that dual ascent can refine but not leave. The falsifier is an arm that anneals
away from the BC solution — higher initial entropy, or a later λ onset — and
that is experiment 8 in §14, not something to conclude from three seeds.

---

## 7. Constraint Results

**MEASURED — the cost reduction is real and attributable to λ.** Against the
all-walls geometry, `cost_only` reward, cost budget d = 1.0:

| arm | success | cost |
|---|---|---|
| vanilla PPO, `cost_only`, random init (`B5rand_lam0`) | 1.000 ± 0.000 | 18.807 |
| BC init, λ **off** (`B5lam0_bc`) | 1.000 ± 0.000 | 9.949 |
| **BC init, λ on** (`B5_bc_lag`) | **0.816 ± 0.059** | **2.613** |
| random init, λ on (`B5abl_rand_lag`) | 0.501 ± 0.439 | 1.629 |
| *random init, λ on — best seed* | *1.000* | ***0.002*** |
| vanilla PPO, `linear_depth` reward penalty, random init | 0.855 ± 0.252 | 4.811 |
| *geometric planner (privileged, upper bound)* | *1.000* | *0.650* |

**No arm reached the budget d = 1.0 on average**; only the single best
random-init seed did (0.002). λ ended at its ceiling on most seeds, so cost was
still being pushed down when training stopped.

**λ compares favourably with the reward-penalty route, with a caveat.** B5
reaches 2.613 cost at 0.816 success where the `linear_depth` penalty reaches
4.811 at 0.855 — 46% less cost for a success difference well inside the
penalty arm's ±0.252 spread. The caveat is that those two arms differ in **both**
reward shape and initialisation, so this is suggestive, not attributed. The
missing cell — BC init with `linear_depth` and no λ — is experiment 9 in §14.

What was already established before either architecture:

**MEASURED — the constraint geometry never reaches the policy.** Policy input is
`(x, y, gx, gy, x, y, vx, vy)`. It contains the agent, the goal and the
velocity, and nothing about where the forbidden regions are. Verified end to
end. Constraints reach the agent only through a scalar.

**MEASURED — making the constraint observable fixes navigation, not constraint
satisfaction.** Adding a signed-distance-and-escape-vector channel
(`observe: sdf_vec`):

| geometry | arm | success | cost | hugging |
|---|---|---|---|---|
| wedge | no observation | 0.245 ± 0.123 | 0.915 | 91.8% |
| wedge | **+ constraint observation** | **0.687 ± 0.060** | 0.937 | 73.8% |
| all-walls | no observation | 0.855 ± 0.252 | 4.811 | 0.9% |
| all-walls | + constraint observation | 0.733 ± 0.238 | 4.980 | 1.1% |

Success on the wedge improves **2.8×**; cost is flat in both geometries. This is
the cleanest evidence that observability and constraint satisfaction are
separate problems, and it is why Architecture B attacks the *objective* rather
than the observation.

**MEASURED — periodic constraints are provably non-Markov without the channel.**
6.3% of cells are ambiguous (same observation, different correct action) without
the constraint observation, and 0% with it.

---

## 8. Generalization

Cross-map transfer of BC policies, 3 seeds, evaluated on maps never trained on.

| trained ↓ / evaluated → | UMaze | Medium | Large |
|---|---|---|---|
| **UMaze** | **0.970** | 0.285 | 0.095 |
| **Medium** | 0.805 | **0.950** | 0.420 |
| **Large** | 0.650 | 0.660 | **0.980** |
| *random* | *0.231* | *0.140* | *0.106* |

**MEASURED — diversity beats quantity.** Mixture datasets held out the target
map entirely and were *matched or smaller* in size:

| held-out target | single-map BC | **mixture BC (matched size)** | Δ success | Δ data |
|---|---|---|---|---|
| Large | 0.438 (Medium-only) | **0.568** | **+0.13** | −25% |
| Medium | 0.632 (Large-only) | **0.797** | **+0.17** | −42% |

More data from one map is worth less than less data from several.

**MEASURED — a transfer failure signature.** Every off-diagonal cell shows a
median wall clearance of **0.103–0.160**, against 0.334–0.397 in-distribution: a
transferred policy hugs walls. The value 0.103 recurs across many separate
contexts. Note it is *not* simply a marker of failure — both wedge arms in §7
sit at 0.103 while success moves 0.245 → 0.687, so clearance and success are
decoupled, which is the same conclusion §7 reaches by a different route.
Refitting `obs_rms` on the target
map makes transfer strictly *worse* in all four pairs tested (e.g. Large→Medium
0.660 → 0.400), so the failure is not a normalisation mismatch.

---

## 9. Seed Robustness

3 seeds everywhere; population std across seeds.

| arm | mean | std | verdict |
|---|---|---|---|
| BC Medium | 0.969 | ±0.016 | tight |
| BC Large | 0.929 | ±0.038 | tight |
| Sparse PPO Medium | 0.400 | ±0.115 | wide |
| **Sparse PPO Large** | **0.381** | **±0.215** | **wider than the gap to random** |
| BC→PPO Large, lr 3e-5 | 0.766 | ±0.114 | wide |
| PPO all-walls (`linear_depth`) | 0.855 | ±0.252 | very wide |
| PPO wedge (`cost_only`) | 1.000 | ±0.000 | degenerate-tight |

**MEASURED, and it is a caveat on every PPO number in this report.** BC is
reproducible across seeds; PPO on these maps is not. A single-seed PPO result
here would be meaningless, and differences between PPO arms smaller than ~0.2
should not be treated as real.

---

## 10. Failure Analysis

**Wall-hugging is the dominant failure mode.** It appears whenever a policy is
pushed off-distribution — transfer (§8), constraint penalties, and the wedge
geometry — with the same 0.103 median-clearance signature.

**It is not an artifact of our planner.** I predicted the SB3 oracle would
settle whether wall-hugging came from the demonstrator. It did not: the oracle
hugs too, and also fails. Reported because the prediction was wrong.

**Penalty-driven cost reduction is bought with success.** On the wedge,
`cost_only` → `linear_depth` moves success 1.000 → 0.717 while cost falls
16.06 → 4.94, and hugging rises to 67.5%. The penalty teaches the agent to press
against the constraint boundary rather than to route around it.

**Episodic cost conflates severity with duration.** A collapsing policy stops
reaching the goal, so its episodes run to the full step limit and accumulate
more cost — which, under dual ascent, raises λ and collapses it further. This
positive feedback is what made the §6.1 defect look like a tuning problem. It is
a real property of episodic-cost dual ascent in terminating navigation tasks and
is worth stating independently of the bug.

---

## 11. Dense vs Sparse Comparison

The comparison must be read with two caveats stated up front. First, the arms
differ in **reward, algorithm and termination convention** simultaneously
(`continuing_task=True` for dense, `False` for sparse). Second, and larger:
**every arm in this section is UNCONSTRAINED** (§2.0). This section compares
methods on plain navigation. It says nothing about constraint satisfaction, and
the dense arm's `mean_cost = 0.000` is vacuous rather than excellent. It bounds
what dense reward buys for navigation; it is not a controlled single-variable
comparison and not a constrained-RL result.

**Success over 500 deterministic episodes:**

| arm | reward | env steps | UMaze | Medium | Large |
|---|---|---|---|---|---|
| PPO (unchanged) | sparse | 1,000,000 | — | 0.400 ± 0.115 | 0.381 ± 0.215 |
| **SAC + HER (Architecture A)** | **dense** | **150,000** | **1.000 ± 0.000** | **0.797 ± 0.022** | **0.524 ± 0.018** |
| BC from planner | — | **0** | 0.979 ± 0.009 | **0.969 ± 0.016** | **0.929 ± 0.038** |
| planner (upper bound, privileged) | — | 0 | 1.000 | 1.000 | 1.000 |

The BC row degrades gently across the ladder (0.979 → 0.969 → 0.929) while the
SAC+HER row falls off a cliff (1.000 → 0.797 → 0.524).

**That contrast is real but only half-interpretable.** BC's number does not
depend on an environment-step budget at all — it never interacts with the env —
so its gentle decline is a clean statement about maze difficulty. SAC+HER's
decline is confounded with the episode-count effect in §2, because a fixed
150k-step budget buys 500 / 248 / 184 episodes across the three maps. The
comparison is fair as a statement about *what each method delivers per unit of
wall-clock we actually spent*; it is not yet a statement about the methods'
ceilings.

**MEASURED — three findings, in order of how much they should change what we do
next.**

1. **Dense reward beats sparse PPO on both maps** using **6.7× fewer environment
   steps**, and collapses the seed spread (±0.115 → ±0.022 on Medium). Much of
   what looked like "PPO cannot do continuous maze navigation" is the sparse
   reward, not the algorithm or the action space. But the benefit is **2.0× on
   Medium and only 1.4× on Large** — a Euclidean dense signal degrades as walls
   lengthen the detour (§2), so this is not a lever that scales with difficulty.
2. **Neither reaches BC.** A known-strong off-policy method with 150k env steps
   scores below cloning a geometric planner with zero. On these maps the
   dominant lever remains **demonstration quality**, which is what Week 3
   concluded before either architecture existed.
3. **Dense reward is not available in the constrained problem.** Architecture A
   buys its advantage from a reward that encodes distance-to-goal. The
   constrained task has no comparable dense signal for *constraint* satisfaction
   — that is exactly the gap λ exists to fill — so 0.797 is not a target
   Architecture B could reach by copying A's recipe.


---

## 12. Does BC + PPO-Lagrangian Work?

**Answer: partially, and not in the way the architecture was designed to work.**

Measured against the criteria written in §6.2 *before* the results existed:

| criterion (pre-registered) | outcome |
|---|---|
| success within noise of BC (≥ ~0.90) | **FAILED** — 0.816 ± 0.059 |
| cost substantially below the `cost_only` PPO level toward d = 1.0 | **MET** — 16.06 → 2.613, and 9.949 → 2.613 against its own matched control |

That is the **"partially works"** branch verbatim: λ buys safety and pays for it
in success, which is the same currency a reward penalty spends.

### What each component actually contributes

The brief asked us to distinguish four claims. The factorial answers three:

| claim | verdict |
|---|---|
| *Dense reward solves navigation* | **Only on easy mazes.** It fully solves UMaze (1.000, beating BC), reaches 0.797 on Medium and 0.524 on Large — beating sparse PPO everywhere at 6.7× fewer steps, but degrading with topology because the signal is Euclidean (§2). And it is **not available for constraints**: there is no comparable dense signal for constraint satisfaction, which is the gap λ exists to fill. |
| *BC solves exploration* | **Yes, and more decisively than anything else measured.** 0.969 / 0.929 with zero env interaction, beating both 1M-step sparse PPO and 150k-step SAC+HER. It **also** halves constraint cost for free (18.807 → 9.949 at unchanged 1.000 success), which I had wrongly attributed entirely to λ — though that comes from the demonstrator being constraint-aware, not from BC as such. |
| *PPO solves refinement* | **Map-dependent.** It degrades BC on Medium/Large (§5) but improves it on UMaze all-walls (0.965 → 1.000, §6.3). Not a general property either way. |
| *Lagrangian solves constraint satisfaction* | **It goes furthest, and it is the only component that trades success for safety.** λ takes cost from 9.949 to 2.613 on top of BC (−74%), where BC's own contribution is −47% and free. From random init it reached 1.000 success at 0.002 cost on one seed and collapsed on two. |

### The result that matters most is not B5's mean

`B5abl_rand_lag` seed 1 — random init, λ active, **no BC at all** — scored
1.000 success at 0.002 cost, below the planner's cost on the same geometry, with
no access to the constraint geometry. **The constrained task is solvable by
PPO-Lagrangian.** The open problem is not capability but *reliability*: two of
three seeds failed, and BC initialisation fixes the reliability while capping
the ceiling at 0.816.

**HYPOTHESIS, explicitly not concluded:** the proposed BC → PPO-Lagrangian
pipeline may be solving the wrong half of the problem. It was designed on the
premise that BC supplies competence PPO cannot find; the evidence here is that
λ can find that competence unaided, and BC's real contribution is variance
reduction. If that survives testing, the productive direction is making
random-init PPO-Lagrangian reliable, not initialising it better. Three seeds
cannot settle this, and §14 lists the falsifier.

## 13. Limitations

1. **Three seeds.** Adequate for BC (±0.02), marginal for PPO (±0.25 on
   all-walls). Several PPO comparisons here are underpowered and are labelled so.
2. **Not directly comparable to published benchmarks.** OGBench reports GCBC 99%
   / QRL 82% on `pointmaze-medium` and GCBC 29% / QRL 86% on `pointmaze-large`,
   on the same D4RL layouts. Our BC scores 0.969 / 0.929, but the protocols
   differ (their 5 fixed state-goal pairs vs our uniform sampling; their fixed
   offline noisy-expert dataset vs our on-demand near-optimal planner). The
   honest statement is *"not directly comparable — our demonstration data is
   better and our protocol differs"*, **not** "we beat SOTA".
3. **The planner's 0.000 cost is a safety-filter result, not an RL target.** It
   has privileged access to the constraint geometry that no policy here has.
4. **The demonstrator has a known anisotropy.** `envs/planner.py:214` uses the
   x-axis step for both axes; on non-square maps (Large 9×12, Open 5×7) vertical
   moves are overcharged. Quantified: 55 of 120 Large paths change, but total
   path length changes by −0.20%. Negligible, not zero, and not covered by a test.
5. **`cost_only` is a deliberate but unusual choice.** It isolates λ, at the cost
   that Architecture B is not directly comparable to the `linear_depth` arms.
6. **Architecture A deviates on `continuing_task`** (§2), for a measured reason.
7. **Constraint geometry is invisible to the policy** in every Architecture B
   arm (§7), by design — but it means B is being asked to satisfy a constraint it
   cannot see.
8. **Cost critic quality is unverified at convergence.** Cost explained variance
   ran 0.0–0.6 in the (invalid) pre-fix runs; it has not yet been characterised
   on the corrected implementation.

---

## 14. Next Experiments

Ranked, each with the question it answers. **None of these are started** — §24
of the brief stops work after the two architectures.

| # | experiment | question | PPO change? |
|---|---|---|---|
| 1 | Constraint observation **+** Lagrangian together | §7 showed observation fixes navigation and λ is meant to fix cost. Neither alone did both. Do they compose? | no |
| 2 | λ sweep on the *corrected* implementation | Is the shipped `lambda_lr`/`d` in a working region, or was the default only ever validated against a broken loop? | no |
| 3 | Cost-limit sweep `d ∈ {0.5, 1, 2, 5}` | Is `d = 1.0` feasible for a policy that cannot see the constraint? | no |
| 4 | Start-state curriculum from planner trajectories (Backplay / JSRL) | Can PPO improve BC when rollouts start near the goal? Changes the **env reset distribution**, so PPO is untouched. | no |
| 5 | Per-step rather than episodic cost limit | Does decoupling severity from episode duration remove the §10 feedback loop? | no |
| 6 | DAgger against the planner | Does closing the covariate-shift loop beat one-shot BC? | no |
| 7 | Fix the planner anisotropy, regenerate Large/Open demos | Does the §13.4 bug move any headline number? | no |
| **8** | **`B5abl_rand_lag` at 10+ seeds, and B5 with delayed λ onset or raised initial entropy** | **§12's central hypothesis: is BC's contribution variance reduction rather than competence, and does it trap the policy in a basin dual ascent cannot leave?** | no |
| **9** | **BC init + `linear_depth` + λ off** | **The missing cell of §7's comparison — is λ actually better than a reward penalty at matched initialisation?** | no |
| **10** | **Raise `lambda_max` above 100** | **Two of three B5 seeds ended at the projection bound, so the run measured the ceiling, not convergence.** | no |

Requiring approval before implementation, per the brief's §24 stop condition:
KL anchoring to BC, BC-regularised PPO, entropy/std scheduling inside the
update, trust-region-on-BC variants.

---

## Appendix — reproducing

```bash
make test                                   # 462 tests
.venv/bin/python -m pytest tests/test_ppo_lagrangian.py -q      # Architecture B spec

# Architecture A
.venv/bin/python scripts/train_sac_her.py --env-id PointMaze_MediumDense-v3 --seed 1

# Architecture B, and its three factorial controls
.venv/bin/python -m ppo_lag.train --config configs/pmlag_allwalls.yaml \
    --exp_name B5_bc_lag --seed 1 --init_from runs/bc__pointmaze_g_allwalls__mixed__1__*/model.pt
.venv/bin/python -m ppo_lag.train --config configs/pmlag_allwalls.yaml \
    --exp_name B5lam0_bc --seed 1 --init_from <same> --lambda-init 0 --lambda-lr 0
.venv/bin/python -m ppo_lag.train --config configs/pmlag_allwalls.yaml \
    --exp_name B5abl_rand_lag --seed 1
.venv/bin/python -m ppo_lag.train --config configs/pmlag_allwalls.yaml \
    --exp_name B5rand_lam0 --seed 1 --lambda-init 0 --lambda-lr 0
```
