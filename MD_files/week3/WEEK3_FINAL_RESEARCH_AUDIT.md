# Week 3 Final Research Audit

**Scope:** external benchmark study + forensic audit of this repository.
**PPO was not modified.** No training was launched. Every experiment below is
either a re-analysis of existing checkpoints or a read-only diagnostic.

**Evidence labels used throughout:** `MEASURED` (regenerated from `runs/` or the
source tree in this audit) · `REPORT-ONLY` (exists in a Week 2/3 report, not
independently reconstructed here) · `INFERRED` · `HYPOTHESIS` ·
`PROPOSED EXPERIMENT`. External claims carry `VERIFIED` / `UNVERIFIED`.

---

## Executive Summary

1. **Our BC result is real, and I failed to refute it.** I hypothesised that our
   0.929 on PointMaze-Large was inflated by an easy goal distribution. It is true
   that 66% of our evaluation episodes have a geodesic under half the maximum —
   but stratifying existing checkpoints by distance shows success is **flat**
   (hardest decile **0.917** vs overall 0.898). `MEASURED`. The hypothesis is
   **refuted**; the number stands.

2. **The comparison that matters:** OGBench (NeurIPS 2024) benchmarks the *same
   D4RL maze layouts* our `PointMaze_Medium/Large-v3` use. Its goal-conditioned BC
   scores **99% medium / 29% large**; ours scores **96.9% / 92.9%**. The medium
   figures agree closely. The large figures differ by 64 points, and after the
   refutation above the remaining explanation is **demonstration quality** — our
   near-optimal clearance-aware planner versus their noisy SAC+waypoint
   controller. `INFERRED`.

3. **Our PPO bottleneck is a named, documented failure mode**, not a novel
   finding: offline→online performance collapse from distribution shift. The
   literature's standard remedies are KL/BC regularisation (which **changes the
   PPO objective**) and start-state curricula (which **do not**).

4. **The highest-leverage PPO-preserving move is a start-state curriculum**
   (Backplay / Jump-Start RL) built from planner trajectories. It is an
   *environment reset-distribution* change; PPO never sees it.

5. **The deepest structural gap is not performance, it is scope.** Every Week 3
   headline is on *unconstrained* navigation. Constraint geometry **never enters
   the observation** (verified end-to-end) — so the temporal/dynamic constraints
   the project actually targets are **not Markov** for the policy as currently
   formulated. Nothing in Week 3 addressed this.

6. **Audit found six correctness issues**, three of them mine from this week. One
   — planner metric anisotropy on non-square mazes — was quantified and turns out
   to be **negligible in effect** (−0.20% path length on Large). Reported anyway.

---

## 1. Our Current Problem Definition

### 1.1 The system as verified from source

| element | verified fact | source |
|---|---|---|
| **State** | `nq=2, nv=2` → `(x, y, vx, vy)`. Goal is *Python* state on the wrapper, not MuJoCo state. Gravity 0. | `assets/point/point.xml`, `point.py:70` |
| **Observation** | **8 floats**, sorted-key flatten of the Dict: `[achieved_goal(2), desired_goal(2), observation(4)]` = `(x, y, gx, gy, x, y, vx, vy)`. **Position appears twice — the observation has rank 6, not 8.** Then z-scored and clipped to ±10. | `spaces/dict.py:73`, `envs/adapters.py:38`, `tests/test_planner.py:78` |
| **Action** | `Box(-1, 1, (2,))`. It is a **force**, `gear=100` ⇒ 100·clip(a) N per slide joint. | `point.xml`, `point.py:56` |
| **Dynamics** | `frame_skip=1`, `timestep=0.01` ⇒ **100 Hz control**, not the 10 Hz the library docstring claims. Δv ≈ 0.2387·u − 0.0024·v. Velocity clipped to ±5 *before* integrating. | `point.py:44,58`; `point.xml`; **MEASURED** below |
| **Reward** | sparse: `1.0` iff ‖achieved − desired‖ ≤ **0.45**, else `0.0`. (Docstring says 0.5; it is 0.45.) | `maze_v4.py:375-382` |
| **Constraint** | axis-aligned boxes. `penalty_at()` adds a **reward** term; `info["cost"]` is a **separate** signal and is **never** added to reward. Physics untouched; episode never ends on violation. | `envs/continuous_constraints.py:421-447` |
| **Termination** | terminate iff within 0.45 of goal (`continuing_task=False`). The env **never truncates itself** — truncation is `TimeLimit` only: UMaze/Open 300, Medium 600, Large 800. | `maze_v4.py:384,414`; `gymnasium_robotics/__init__.py` |
| **Reset/goal noise** | `position_noise_range = 0.25`, applied to **both** reset and goal. | `maze_v4.py:257,310,349` |

### 1.2 Problems A–F: what we actually solve

| | problem | status |
|---|---|---|
| **A** | unconstrained continuous 2D navigation | **DEMONSTRATED** — BC 0.969/0.929; planner 1.000 |
| **B** | static forbidden regions | **DEMONSTRATED** — planner 1.000 @ 0.000 cost; BC 0.977/0.965 at *high* cost |
| **C** | soft constraints (enter allowed, costed) | **DEMONSTRATED** — this is exactly `penalty_only` |
| **D** | temporal constraints | **NOT IMPLEMENTED in continuous control.** GridNav has `lock_ep`/`lock_t*`/`periodic_*`; `envs/continuous_constraints.py` has `KINDS = ("none", "static")` only |
| **E** | dynamic constraints (moving regions) | **NOT IMPLEMENTED in continuous control** |
| **F** | combined constraints | **NOT IMPLEMENTED in continuous control** |

**What the project claims versus what it has shown.** The Week 3 report is explicit
that D/E/F are untouched, so there is no overclaim in writing. But the framing
"constrained continuous navigation" is carried by **A** results. The constrained
numbers we do have (§2) show BC paying 15.6 cost against an expert's 0.628 — i.e.
**B/C are demonstrated as *tasks*, not as *solved*.**

---

## 2. Week 3 Experimental Baseline

All rows `MEASURED` in this audit by re-reading `runs/*/eval*.json`, 500 episodes,
greedy, 3 seeds. Cost is 0 by construction on unconstrained maps.

| Method | Map | Success | Cost | Steps | Clearance | SeedStd | Training |
|---|---|---|---|---|---|---|---|
| PPO random init | Medium | 0.400 | 0.00 | 421 | 0.104 | 0.094 | 1M steps |
| SB3 oracle | Medium | 0.433 | — | 399 | 0.103 | 0.172 | 1M steps |
| **BC only** | Medium | **0.969** | 0.00 | 103 | 0.354 | **0.013** | **0 env steps** |
| BC→PPO lr 3e-4 | Medium | 0.851 | 0.00 | 173 | 0.104 | 0.026 | 1M steps |
| BC+value→PPO lr 3e-4 | Medium | 0.905 | 0.00 | 142 | 0.218 | 0.041 | 1M steps |
| BC→PPO lr 3e-5 | Medium | 0.865 | 0.00 | 157 | 0.103 | 0.016 | 1M steps |
| BC→PPO lr 1e-5 | Medium | 0.831 | 0.00 | 174 | 0.104 | 0.017 | 1M steps |
| PPO random init | Large | 0.381 | 0.00 | 578 | 0.103 | 0.176 | 1M steps |
| SB3 oracle | Large | 0.282 | — | 635 | 0.104 | 0.013 | 1M steps |
| **BC only** | Large | **0.929** | 0.00 | 210 | 0.325 | 0.031 | **0 env steps** |
| BC→PPO lr 3e-4 | Large | 0.454 | 0.00 | 541 | 0.104 | 0.068 | 1M steps |
| BC+value→PPO lr 3e-4 | Large | 0.557 | 0.00 | 482 | 0.116 | 0.161 | 1M steps |
| BC→PPO lr 3e-5 | Large | 0.766 | 0.00 | 324 | 0.112 | 0.093 | 1M steps |
| BC→PPO lr 1e-5 | Large | 0.762 | 0.00 | 330 | 0.171 | 0.153 | 1M steps |
| BC positive-only | UMaze wedge | 0.977 | **4.91** | 75 | 0.349 | 0.010 | 0 env steps |
| BC + aux head | UMaze wedge | 0.979 | 7.30 | 74 | 0.347 | 0.016 | 0 env steps |
| BC naive all-data | UMaze wedge | 0.974 | 13.47 | 78 | 0.368 | 0.011 | 0 env steps |
| BC positive-only | UMaze allwalls | 0.965 | 15.57 | 85 | 0.382 | 0.026 | 0 env steps |
| BC + aux head | UMaze allwalls | 0.981 | 13.41 | 79 | 0.390 | 0.007 | 0 env steps |
| **BC naive all-data** | UMaze allwalls | 0.975 | **7.90** | 71 | 0.399 | 0.003 | 0 env steps |
| **planner (expert)** | all four | **1.000** | 0.63–0.88 | 51–131 | 0.38 | 0.000 | n/a |

`REPORT-ONLY` (in Week 2/3 documents, not regenerated here): Week 2 PPO on the
wedge (0.245 @ 0.90) and all-walls (0.855 @ 5.02); generalisation/mixture tables;
GPU benchmark figures.

---

## 3. Current State of the Art

### 3.1 OGBench — the directly comparable benchmark `VERIFIED`

[OGBench: Benchmarking Offline Goal-Conditioned RL](https://arxiv.org/abs/2410.20092)
(Park et al., NeurIPS 2024 Datasets & Benchmarks). Its `pointmaze-medium` and
`pointmaze-large` use **the same layouts as D4RL's medium/large**, which are the
same maps `gymnasium-robotics` ships as `PointMaze_Medium-v3` / `PointMaze_Large-v3`.
Same 2D point-mass embodiment. Observation is the low-dimensional state including
x-y position — **no map encoding**, exactly like ours.

Success (%), 8 seeds, 1M gradient steps, 5 fixed state-goal pairs:

| dataset | GCBC | GCIVL | GCIQL | QRL | CRL | HIQL |
|---|---|---|---|---|---|---|
| pointmaze-medium-navigate | **99** | 63 | 53 | 82 | 29 | 79 |
| pointmaze-large-navigate | 29 | 45 | 34 | **86** | 39 | 58 |
| pointmaze-giant-navigate | 1 | 0 | 0 | **68** | 27 | 46 |
| pointmaze-medium-stitch | 23 | 70 | 21 | **80** | 0 | 74 |
| pointmaze-large-stitch | 7 | 12 | 31 | **84** | 0 | 13 |

`navigate` datasets come from a **noisy expert**: a SAC low-level directional
policy plus a waypoint controller.

### 3.2 Offline→online collapse `VERIFIED as a phenomenon`

- [Adaptive Behavior Cloning Regularization for Stable Offline-to-Online RL](https://arxiv.org/abs/2210.13846)
  — "the performance of the pre-trained agent may collapse quickly due to the
  sudden distribution shift from offline to online data"; BC constraints prevent
  collapse but slow fine-tuning.
- [Jump-Start Reinforcement Learning](https://proceedings.mlr.press/v202/uchendu23a/uchendu23a.pdf)
  (Uchendu et al., ICML 2023) — "naively performing such initialization in RL
  often works poorly". Guide-policy → exploration-policy curriculum.
- [On Pathologies in KL-Regularized RL from Expert Demonstrations](https://arxiv.org/pdf/2212.13936)
  — as the behavioural policy's predictive variance → 0, KL terms and gradient
  magnitude explode. **`MEDIUM CONFIDENCE`** — the PDF would not parse; read from
  abstract/summary. Re-verify before quoting the mechanism.

### 3.3 Start-state curricula `VERIFIED`

[Reverse Curriculum Generation](https://arxiv.org/abs/1707.05300) (Florensa et al.),
[Backplay](https://openreview.net/pdf?id=H1xk8jAqKQ). Both change the
**start-state distribution**, not the learning rule.

### 3.4 Constrained navigation `VERIFIED`

[Safety-Gymnasium](https://proceedings.neurips.cc/paper_files/paper/2023/file/3c557a3d6a48cc99444f85e924c66753-Paper-Datasets_and_Benchmarks.pdf)
(NeurIPS 2023 D&B): PPO-Lagrangian oscillates during training and frequently
violates; safe-RL methods achieve **bounded, not zero, cost**. CBF safety filters
([CBF-RL](https://arxiv.org/abs/2510.14959)) reach near-zero violation — by
*filtering actions*, which is structurally what our planner does.

### 3.5 Claims that did NOT survive verification

Reported rather than dropped, per scientific-standards §19.

- **"SAC reaches 44.3 on PointMaze_UMaze and 5.6 on PointMaze_Medium."** Surfaced
  by a search engine attributing it to arXiv 2301.12876. I fetched that paper: it
  evaluates **Maze2d and AntMaze, and contains no PointMaze results at all**.
  **DISCARDED.** It would have been a convenient "online RL is weak here" data
  point, which is exactly why it needed checking.
- **GCPO** (NeurIPS 2024), claimed ~100% on PointMaze with 1000 demonstrations.
  The paper's headline task is fixed-wing UAV velocity control and the PDF would
  not parse. **`UNVERIFIED`** — not used as a target.

---

## 4. Fair Benchmark Comparison

| | **ours** | OGBench pointmaze | Safety-Gymnasium |
|---|---|---|---|
| maze layout | D4RL medium / large | **same** | n/a |
| state / action | continuous / continuous 2D force | same | same |
| observation | pos, goal, vel (8, rank 6) | low-dim state + goal | + hazard lidar |
| map given to policy? | **no** | **no** | partially (lidar) |
| reward | sparse (0.45) | goal-conditioned | dense + cost |
| regime | **online PPO / offline BC** | **offline** GCRL | online safe RL |
| demonstrator | near-optimal geometric planner | noisy SAC + waypoint | n/a |
| eval protocol | uniform over all (reset, goal) cells, ±0.25 noise | **5 fixed state-goal pairs** | fixed task |
| episodes / seeds | 500 / 3 | — / 8 | — |
| horizon | 300/600/800 | ≈600 (medium) | 1000 |

**Comparable enough to inform, not to rank.** Same maps and embodiment; different
data regime and different goal sampling. The honest statement is: *our BC is at
or above the strongest offline GCRL numbers on the same maps, using better
demonstrations and an easier-on-average but not-easier-where-it-counts goal
distribution* (§7.1).

---

## 5. Selected Target Model

**TARGET A — PPO unchanged.** Recover and hold the BC policy under fine-tuning:
**≈0.90 Medium / ≈0.85 Large**. Best measured today: 0.865 / 0.766.

**TARGET B — primary. QRL on OGBench pointmaze-navigate: 82% medium / 86% large.**
[Quasimetric RL](https://arxiv.org/abs/2410.20092) as benchmarked in OGBench.

**TARGET C — upper bound. Our geometric planner: 1.000 on all four maps, 0.38
clearance, 0.000 cost on the wedge.**

---

## 6. Why This Is the Correct Target

**Why TARGET B:** same maze layouts, same embodiment, same observation content
(no map given to the policy), published protocol, 8 seeds, and it is the *best*
method on the hardest comparable split rather than the average one.

**Rejected alternatives, with reasons:**

- **GCBC 99% on pointmaze-medium** — rejected as *the* target because it is the
  same method class we already run (BC) and its large-maze number (29%) shows it
  does not scale; using it would set a target we already exceed.
- **GCPO (~100%)** — `UNVERIFIED`, and its headline domain is UAV control, not
  maze navigation.
- **D4RL maze2d normalized scores** — a *normalized return*, not a success rate;
  0–100 there is not comparable to our success fraction.
- **Safety-Gymnasium PPO-Lagrangian** — different task family (lidar hazards,
  dense reward, cost budget). Useful for §12 context, not as a navigation target.
- **CBF / safety-filter methods** — they achieve near-zero violation using
  *privileged geometry and an action filter*. That is our planner, i.e. TARGET C.
  Quoting it as an RL target would be comparing an RL policy to a controller.
- **HIQL / hierarchical methods** — strong (58% large) but solve high-level
  waypoint selection over a learned low-level policy; our question is
  low-level continuous control from a flat policy.

**Why TARGET C must be labelled a bound, not a goal:** the planner reads
`maze.maze_map` and the forbidden-box array, and runs Dijkstra over the whole
maze. The policy receives none of that. It is also an upper bound **for our
current maps only** — it is 1.000 because these four mazes are small and static,
not because 1.000 is universally attainable.

---

## 7. Our Performance Gap

### 7.1 The refutation that reshaped this section

`HYPOTHESIS (mine)`: our Large number is inflated because we sample goals
uniformly while OGBench uses 5 hard pairs.

`MEASURED`, step 1 — the task distribution *is* skewed easy:

| map | mean geodesic | max | frac < ½ max |
|---|---|---|---|
| Medium | 3.75 | 7.93 | 0.520 |
| Large | 6.52 | 15.48 | **0.660** |

`MEASURED`, step 2 — but success does **not** depend on it (existing BC
checkpoints, 3 seeds × 200 episodes, stratified by geodesic):

| quartile | Medium | Large |
|---|---|---|
| Q1 (shortest) | 1.000 | 0.880 |
| Q2 | 0.973 | 0.927 |
| Q3 | 0.960 | 0.880 |
| Q4 (longest) | 0.960 | 0.907 |
| **hardest decile** | **0.950** | **0.917** |

**The hypothesis is refuted.** On Large the hardest decile (0.917) is *above* the
overall mean (0.898). Our BC does not owe its score to short tasks.

`INFERRED`: the 64-point gap to OGBench's GCBC on large is therefore attributable
to **demonstration quality and data regime** — a near-optimal, clearance-aware,
freshly-generated planner dataset versus a fixed offline dataset from a noisy
SAC+waypoint controller.

### 7.2 Gap table

| metric | our best | TARGET B (QRL) | TARGET C (planner) | gap to C |
|---|---|---|---|---|
| Success, Medium | **0.969** (BC) | 0.82 | 1.000 | −0.031 |
| Success, Large | **0.929** (BC) | 0.86 | 1.000 | −0.071 |
| Success, Large (PPO-based) | 0.766 | 0.86 | 1.000 | −0.234 |
| Constraint cost, all-walls | 7.90 (best BC arm) | n/a | **0.628** | **12.6×** |
| Path length, Large | 210 steps | n/a | **131** | 1.60× |
| Median clearance, Large | 0.325 (BC) | n/a | 0.382 | −0.057 |
| Seed std, Large | 0.031 (BC) | — (8 seeds) | 0.000 | — |
| Unseen-map success | 0.628 (3-map mixture) | n/a | 1.000 | **−0.372** |

**The two real gaps are not success on trained maps.** They are
**constraint cost (12.6×)** and **generalisation to unseen geometry (−0.372)**.

---

## 8. Full Methodology Audit

### Environment
`MEASURED`: four maps, all stock axis-aligned corridor mazes on a unit grid;
UMaze and Open are saturated (BC 0.979/0.989); Medium and Large discriminate.
`MEASURED`: a UMaze-trained BC policy scores **0.095 on Large — below the 0.106
random baseline**. `INFERRED`: our environment suite has **one geometry family**
and no bottleneck/multi-route/random maps; §18 families B/C/E/F do not exist.
This is the binding limit on any generalisation claim.

### Observation
`MEASURED`: 8 dims of **rank 6** — position is duplicated at `obs[0:2]` and
`obs[4:6]`. No map, no obstacle, no constraint information. `INFERRED`: the policy
must infer the maze from reward alone, which is memorisable for a fixed map and
is exactly why transfer collapses (0.929 → 0.163). The literature (OGBench) uses
the same observation and gets the same qualitative outcome, so this is a *design
choice shared with the field*, not an error — but it caps generalisation.
`MEASURED`: refitting `obs_rms` on the target map makes transfer **worse** in all
four pairs, so the normaliser is not the confound.

### Action
`MEASURED`: `Box(-1,1,2)` force, **100 Hz**, Δv ≈ 0.2387·u per step. The
planner's controller commands `speed=10, kv=2`, so `|action| ≥ 10` almost always
⇒ **saturated bang-bang**. `INFERRED`: BC therefore imitates a near-bang-bang
demonstrator, and its learned σ (0.20–0.35) sits on top of an already-saturating
mean — plausible amplification of the Week 3 std hypothesis.
`MEASURED`: BC learns σ = 0.20–0.35 against a fresh policy's σ = 1.0.

### Reward
`MEASURED`: sparse `{0, 1}` at 0.45; constraint enters as a **reward penalty**
(`penalty_at`), while `info["cost"]` is kept out of reward entirely — verified
across `ContinuousConstraintWrapper`, `EpisodeCostWrapper`, and by grep for every
reward mutation. `INFERRED`: this cleanly separates *reward-design* from
*optimisation* limits, and Week 3's LR sweep showed the Large failure was mostly
**optimisation** (0.454 → 0.766 from lr alone) while Medium's residual gap was
**not** (flat across a 30× lr range).

### Demonstrations
`MEASURED`: the planner minimises ∫(1 + 4·clearance-shortfall) ds subject to hard
wall clearance 0.10 and never entering a forbidden box. 4,600 episodes / 380,196
transitions. `MEASURED`: **is the dataset a stronger source of performance than
PPO? Yes, decisively** — BC with 0 environment steps beats 1M-step PPO 2.4×, and
demonstration *diversity* beats *quantity* (a 3-map mixture with 25–42% less data
generalises +0.13 to +0.17 better).
`MEASURED` coverage rule: violating demonstrations help iff they supply state
coverage the positive set lacks — on all-walls Dataset A contains **zero**
near-wall states, and adding violations halves the cost; on the wedge, where
coverage already exists, it triples it.

### Generalization
`MEASURED` transfer matrix (BC seed 1, 200 eps): diagonal 0.95–0.98; off-diagonal
0.095–0.805. Training on harder geometry transfers better. Mixture training
recovers roughly half the gap (0.438 → 0.628 held-out Large).

### Constraints — the deepest gap
`MEASURED`, traced end-to-end: **the forbidden-region geometry never enters the
observation.** The wrapper never touches `observation_space`, returns `obs`
verbatim, and `info["cost"]`/`info["violation"]` never reach the agent.
`INFERRED`: for a **static** constraint on a **fixed** map this is learnable —
the region is a fixed function of (x, y), so the policy can memorise it from
reward. For **temporal** or **dynamic** constraints it is **not Markov**: the
policy would have to infer hidden constraint state it has never been shown.
**This means Problems D/E/F are not merely unimplemented — they are not solvable
under the current observation contract.** That is the single most important
structural finding in this audit.

### Evaluation
`MEASURED`: 500 episodes, greedy and sampling, 3 seeds, via one shared
`scripts/eval.py` so BC, PPO, SB3 and random are scored identically.
`MEASURED` weakness: 3 seeds (OGBench uses 8), transfer matrix is 1 seed per cell,
and our goal distribution differs from the external protocol (§7.1 — checked, not
a confound for success, but still not identical).

### Correctness issues found

| # | issue | severity |
|---|---|---|
| 1 | **Planner metric anisotropic on non-square mazes** — `planner.py:214` uses `step_x` for both axes. `MEASURED`: dy/dx = 0.750 (Large), 0.714 (Open), 1.000 (UMaze, Medium). 55/120 Large paths differ from a corrected planner — but mean path length changes by **−0.20%**. **Real but negligible.** | low, fix for correctness |
| 2 | `violation: backtrack` is **dead and broken** — `PointMazeEnv` has no `set_state` (`MEASURED`: `hasattr → False`; it lives on `.point_env`). Zero tests, no config uses it. | low (unused) |
| 3 | `coerce_env_kwargs` (`ppo/config.py:346`) **has no call site** — the `"False"`-is-truthy bug it documents may be live on the CLI path. | medium |
| 4 | `load_init_checkpoint` restores the **critic** too, so without `--fit-value` PPO inherits a BC-shaped-but-untrained critic, not a fresh orthogonal one. Affects Phase 3 interpretation. | medium |
| 5 | My doc errors: `bc/dataset.py:11` cites `validate_no_leakage`, **which does not exist** (the property *is* checked, by `tests/test_dataset.py::test_stored_observations_match_a_live_env`); `bc/train.py:74,246` say the safety head predicts "1 = safe" when it predicts **1 = violation**; `planner.py:251` says "velocity PD" but it is **P-only**. | doc-only |
| 6 | `slow` marker unregistered in `pyproject.toml`. | cosmetic |

Also noted, not bugs: three shipped configs (`pointmaze_e_*`) use **negative
`ent_coef`**, making entropy a *penalty* — a deliberate Week 2 experiment that
must not be read as a bonus. Library docstrings are wrong about control frequency
(10 Hz claimed, 100 Hz actual) and goal radius (0.5 claimed, 0.45 actual).

---

## 9. PPO Bottleneck Analysis

`MEASURED`: every BC-initialised run, at every learning rate, on both maps, starts
at 0.92–0.99 training success and **ends lower**. Never recovers.

| arm | start → end | EV early | EV late |
|---|---|---|---|
| BC init, Large (3 seeds) | 0.90–0.96 → 0.33–0.58 | 0.64–0.69 | 0.79–0.92 |
| BC+value, Large | 0.90–0.95 → 0.43–0.73 | **0.91–0.93** | 0.91–0.96 |
| BC init, Medium | 0.97–0.99 → 0.83–0.90 | 0.69–0.75 | 0.93–0.97 |

`MEASURED`: lowering lr 10× recovers most of the Large loss (0.454 → 0.766) and
**none** of Medium's (0.851 → 0.865 → 0.831 across a 30× range).
`MEASURED`: Large yields 2,024–2,780 episodes per 1M steps; Medium 5,551–7,709.
`MEASURED`: one seed (Large, lr 1e-5) reached **0.966**, above BC-only's 0.929 —
so improvement is *possible* but unreliable (that arm's std is 0.153).

---

## 10. Competing Hypotheses

| H | claim | evidence for | evidence against | falsifying experiment | expected if true |
|---|---|---|---|---|---|
| **H1** | exploration destroys a good deterministic policy | degradation is immediate and universal | one seed *improved* on BC | std sweep at BC init | monotone improvement as σ → 0 |
| **H2** | inherited σ (0.20–0.35) too large | untested; LR is ruled out on Medium; controller already saturates | none yet | **std sweep** — the same experiment separates it from H1 by whether σ→0 helps *and* whether entropy collapses | Medium gap closes at small σ |
| **H3** | sparse reward ⇒ poor advantages | Large (fewer episodes/1M) is worse and gains most from lower lr | Medium has 3× the episodes and still degrades | log advantage distribution + successful-rollout fraction | advantage variance ≫ mean; success fraction < 0.2 |
| **H4** | critic mismatch | value pretraining helped (+0.10 Large) | **degradation persisted at EV 0.92** — H4 is *weakened* | already run | would have been fixed by pretraining; it was not |
| **H5** | updates drift too far from BC | literature says this is the standard mechanism | not measured here | log KL(BC‖current) per update | KL rises monotonically with the success drop |
| **H6** | rollouts dominated by failures | consistent with Large/Medium split | not directly measured | log successful-rollout fraction per update | fraction falls before success does |
| **H7** | long-horizon credit assignment | Large horizon 800 vs Medium 600; Large is worse | Medium also degrades | compare degradation vs horizon at matched episode count | degradation ∝ horizon |

**H4 is the only hypothesis currently weakened by evidence.** H2 and H5 are the
leading untested candidates, and one instrumented run distinguishes H3/H5/H6.

---

## 11. Minimum Diagnostic Experiment Set

Five experiments, chosen to maximise hypotheses-separated per run.

| P | experiment | separates | PPO changed? | cost |
|---|---|---|---|---|
| **P0** | **Action-std sweep at BC init** — train BC with fixed σ ∈ {0.05, 0.1, 0.2, 0.35}, hand each to unchanged PPO | **H1 vs H2** | **No** — initialization (§14 lists this as PPO-preserving) | 12 runs ≈ 1 h |
| **P0** | **Instrument PPO** — log per-update KL(BC‖current), advantage mean/var, successful-rollout fraction, entropy, σ | **H3 vs H5 vs H6** | **No** — logging only, no loss/update change | instrumentation + reuse existing runs |
| **P1** | **Start-state curriculum** from planner trajectories (Backplay/JSRL): reset onto a state along an expert path, anneal backwards | can PPO improve BC when rollouts start near reward? | **No** — env reset distribution | 12 runs ≈ 1 h |
| **P1** | **Constraint geometry into the observation** (signed distance to nearest region, or local occupancy) | is the constrained task even Markov for the policy? | **No** — observation change | 12 runs |
| **P2** | **Held-out-geometry benchmark** on §18 families (L, S, bottleneck, random) | does mixture BC generalise beyond one maze family? | **No** — data + env | planner already supports it |

Deliberately **excluded**: any sweep whose outcome we can already predict, and
anything requiring a PPO change (§13).

---

## 12. PPO-Preserving Improvements

Ranked by expected value.

1. **Start-state curriculum from planner trajectories** (Backplay / JSRL). Directly
   targets the measured failure and is an environment change.
2. **More environment families** (§18 B/C/E/F + random maps). Mixture training was
   the largest generalisation lever measured (+0.13/+0.17 with *less* data).
3. **Constraint geometry in the observation.** Required before D/E/F are even
   well-posed.
4. **Initialisation changes**: σ at handoff; critic pretraining (already helps).
5. **Hard-negative mining / DAgger** — Phase 5/7, never run; the coverage rule
   from Phase 4 predicts they should help where coverage is the deficit.
6. **Demonstration quality**: fix planner anisotropy (small), and consider
   trajectory smoothing so BC does not imitate a saturated bang-bang controller.
7. **Evaluation rigour**: 8 seeds to match OGBench; report a fixed hard-pair split
   alongside the uniform one.

---

## 13. PPO Changes Requiring Approval

**All of the following REQUIRE USER APPROVAL and none has been implemented.**

| change | what it touches | why it is tempting |
|---|---|---|
| **KL anchoring to the BC policy** | adds a term to the PPO objective | the literature's standard fix for exactly our failure |
| **BC-regularised PPO / adaptive BC coefficient** | adds a loss term | shown to prevent offline→online collapse |
| **PPO-Lagrangian** | adds dual variable + cost critic | the principled route to Problems B/C |
| **Entropy or σ scheduling inside the update** | changes exploration mechanism | if H2 is confirmed and initialisation alone is insufficient |
| **Trust-region-on-BC variants** | changes the update rule | bounds drift directly |

**Note on the P0 std sweep:** it sets the *initial* `actor_logstd` via BC training
and lets PPO train it as usual. §14 of the brief lists "initialization changes" as
PPO-preserving, so I read it as **not requiring approval** — but it is adjacent to
"policy distribution" and "exploration mechanism" on the frozen list, so I am
flagging it rather than assuming.

---

## 14. Recommended Experimental Roadmap

| Priority | Experiment | Hypothesis | PPO changed? | Cost | Expected information | Expected impact |
|---|---|---|---|---|---|---|
| **P0** | Action-std sweep at BC init | H1 vs H2 | No | 12 runs, ~1 h | Separates the two leading explanations of the Medium gap, where LR is ruled out | High — decides whether the fix is initialisation or objective |
| **P0** | Instrument PPO (KL, advantages, success fraction, entropy) | H3, H5, H6 | No (logging) | ~0 | Three hypotheses from one run | High — cheapest information in the set |
| **P1** | Start-state curriculum from planner paths | can PPO ever improve BC? | No (env reset) | 12 runs, ~1 h | Tests the literature's PPO-preserving remedy | High — if it works, unblocks BC→PPO entirely |
| **P1** | Constraint geometry in the observation | is the constrained task Markov? | No (obs) | 12 runs | Precondition for Problems D/E/F | High — structural |
| **P2** | §18 environment families + mixture BC | does generality survive new topology? | No | data work | The project's actual objective | High but slower |
| **P2** | Hard-negative mining (Phase 5) | coverage rule | No | 6 runs | Tests Phase 4's prediction | Medium |
| **P3** | Fix planner anisotropy, re-run Large | is the demonstrator biased? | No | 1 fix + 6 runs | Already measured at −0.20% — low information | Low; do it as hygiene |
| **P3** | CNN / spatial encoder (§12) | representation | No | 33–112× cost | Blocked: K80s cannot run CUDA | Deferred |

---

## 15. Final Week 3 Conclusions

1. **Our BC result survived a genuine attempt to refute it.** The easy-goal
   hypothesis was tested and rejected; success is flat across difficulty.
2. **Data quality, not algorithm, explains our position relative to the
   literature.** OGBench's GCBC on the same layouts gets 29% on large where we get
   92.9%, and the difference is the demonstrator.
3. **The PPO bottleneck is a known failure mode with known remedies**, most of
   which change the objective — but the strongest one (start-state curricula) does
   not, and we have not tried it.
4. **The real gaps are constraint cost (12.6× the expert) and unseen-geometry
   generalisation (−0.372)**, not success on trained maps.
5. **The binding structural limit is the observation contract.** Constraints reach
   the policy only through scalar reward. Static constraints on fixed maps are
   memorisable; temporal and dynamic constraints — the project's actual objective —
   are **not Markov** under this contract and cannot be solved without changing it.
   That, and not any PPO hyperparameter, is what most limits this system.
6. **Six correctness issues found; one quantified and dismissed.** The planner
   anisotropy bug is real, affects 55/120 Large paths, and changes path length by
   −0.20%. Reported because it was found, not because it matters.
