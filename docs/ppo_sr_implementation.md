# PPO + Sibling Rivalry — implementation

**Paper.** Alexander Trott, Stephan Zheng, Caiming Xiong, Richard Socher,
*Keeping Your Distance: Solving Sparse Reward Tasks Using Self-Balancing Shaped Rewards*,
NeurIPS 2019. [PDF](https://proceedings.neurips.cc/paper/2019/file/64c26b2a2dcf068c49894bd07e0e6389-Paper.pdf) ·
reference implementation [`salesforce/sibling-rivalry`](https://github.com/salesforce/sibling-rivalry).

**Code.** `ppo_sr/` (a separate package; `ppo/` is not modified), `configs/ppo_sr/`,
`tests/test_ppo_sr.py`, `scripts/{make_sr_configs,sr_calibrate,eval_sr,plot_sr,plot_sr_trajectories}.py`.

This document is organised as PPO_SR.md section 2 asks: first the algorithm, then three
explicitly separated sections — **§6 reproduced from the paper**, **§7 adaptations forced
by our environment**, **§8 implementation assumptions**. Measurements are in
`docs/ppo_sr_results.md`.

---

## 1. The rewards

Let `d(x, y)` be Euclidean distance, `g` the episode goal, `δ` the success radius,
`s_T` the terminal state of an episode, and `m(s)` the map from a state to its
equivalent goal (here, the ball's `(x, y)`).

### 1.1 The original sparse reward (paper Eq. 1)

```
r(s, g)  =  1   if d(s, g) <= δ
            0   otherwise
```

paid once, on the terminal transition. This is the task. It is also what
`PointMaze_*-v3` (the *unsuffixed*, i.e. sparse, ids) emits, and it is what
`episodes.csv::episodic_return` records **on every arm** — see §5.

### 1.2 The naive dense distance reward (paper Eq. 2)

```
r̃(s, g)  =  1        if d(s, g) <= δ
            -d(s, g)  otherwise
```

also terminal-only. A state that globally optimises `r̃` also achieves the goal, so `r̃`
preserves the global optimum of `r`. The problem is the *local* optima: "the agent may
need to increase its distance to the goal in order to eventually reach it."

Our `euclid_terminal` arm is exactly this. Our `euclid_dense` arm is PPO_SR.md section 4's
per-step variant, `r_t = -‖x_t − g‖` at every step, which is *not* in the paper — see §4.

### 1.3 The Sibling Rivalry reward (paper Eq. 3)

```
r'(s, g, ḡ)  =  1                            if d(s, g) <= δ
                min[0, -d(s, g) + d(s, ḡ)]   otherwise
```

where `ḡ` is the **anti-goal**: a state the agent should avoid. The `min[0, ·]` is the
self-balancing part. Read it as: *you are only penalised for your distance to the goal to
the extent that you are not also far from the anti-goal.* Two limits make it concrete:

* `ḡ = s_T` (the anti-goal coincides with where you ended) → `r' = -d(s,g) = r̃`. SR
  degenerates to naive shaping. Pinned by
  `test_sr_reduces_to_naive_shaping_when_the_siblings_coincide`.
* `d(s, ḡ) ≥ d(s, g)` (you ended far from the anti-goal) → `r' = 0`, the best available
  non-success payout. Ending somewhere *different* is rewarded even if it is not closer.

And once the agent succeeds, `r' = 1 = r`: **the shaped reward converges to the sparse
one**, so no new optimum is introduced. That is the paper's central claim, and it is why
SR needs no reward engineering to "turn off" later.

The reference implementation computes this as
`clamp(drg − dra, −inf, 0)` with `drg = −d(s,g)`, `dra = −d(s,ḡ)` — identical.

---

## 2. How sibling rollouts are generated

A **sibling pair** is two independently sampled trajectories sharing the same starting
state and the same goal, drawn from the same policy. The paper: *"we extend the naive
distance-based shaped reward to handle sibling trajectories, pairs of independently
sampled trajectories using the same policy, starting state, and goal."*

`ppo_sr/collect.py` gets this **from the seed, with no new environment code**. `ppo_sr`
runs a `SyncVectorEnv` with an even `num_envs` and resets it with a per-sub-env seed list
in which sub-envs `2i` and `2i+1` share a seed:

```python
envs.reset(seed=[k0, k0, k1, k1, k2, k2, ...])
```

This is exact, not approximate, because **every** source of episode variation in PointMaze
goes through `self.np_random`: the goal cell, the goal jitter, the reset cell, the reset
jitter — and the initial velocity is not random at all (`point.py::reset_model` is
`set_state(init_qpos, init_qvel)`). Verified: stepping a freshly paired batch with
identical actions produces identical trajectories, so **the only source of divergence
between siblings is the policy's own action sampling** — which is the paper's definition.
Pinned by `test_paired_seeding_gives_byte_identical_start_and_goal_in_raw_state`.

The pair identity is re-asserted on every reset, and it is asserted on **raw MuJoCo
state**, never on observations. Under `normalize_obs` the shared `RunningMeanStd` is
updated by each sub-env in index order, so sibling `2i+1` normalises against a statistic
sibling `2i` has just moved: identical raw states give numerically *different*
observations. That is harmless — SR needs the same `(s0, g)`, a raw-state property — but
an observation-level assertion would fire on every reset.
Pinned in both directions by
`test_normalize_obs_makes_paired_observations_differ_even_though_raw_state_matches`.

---

## 3. Closer, farther, the anti-goal, and which trajectories are retained

Paper Algorithm 1, transcribed in `ppo_sr/collect.py::relabel_and_select`:

```
Sample s0, g ~ ρ
τ_a ← π_θ(·)|s0,g                       # collect rollout
τ_b ← π_θ(·)|s0,g                       # collect sibling rollout
Relabel τ_a reward using r' and ḡ ← m(s_T^b)
Relabel τ_b reward using r' and ḡ ← m(s_T^a)
if d(s_T^a, g) < d(s_T^b, g):  τ_c ← τ_a ;  τ_f ← τ_b
else:                          τ_c ← τ_b ;  τ_f ← τ_a
if d(s_T^c, s_T^f) < ε  or  d(s_T^c, g) < δ:
        add τ_f and τ_c to D
else:   add τ_f to D
Apply the on-policy algorithm to update θ using D
```

* **Closer / farther** is decided purely by terminal distance to the goal. `τ_c` is the
  one that ended nearer.
* **The anti-goal is MUTUAL**: each trajectory's `ḡ` is the *other* one's terminal state.
  Using its own would collapse `r'` to `r̃` (§1.3), which is a silent failure — pinned by
  `test_each_trajectory_uses_the_other_siblings_terminal_state_as_its_anti_goal`.
* **`τ_f` is always retained.** Only `τ_c` is conditional. The paper's reasoning: the
  closer rollout's terminal state *estimates the location of the local optimum*, and
  "ignoring `τ_c` during gradient estimation helps prevent the policy from converging to
  local optima" — but "in practice it can be beneficial to learn directly from `τ_c`",
  hence the threshold.
* **`ε` is the inclusion threshold**, in world units. Low ε discards `τ_c` aggressively
  and pushes toward exploration; high ε keeps everything and permits premature
  convergence (paper appendix C). `ε = ∞` always includes `τ_c`.

The selection rule is applied **only on the SR arm**. The baselines keep every episode,
because the rule is part of Sibling Rivalry, not part of PPO. All arms consume the same
number of *environment steps* — the x-axis of every curve — so SR simply trains on fewer
of them. That is the algorithm, not a handicap, and `sr.csv::n_retained` records it.

Truth table pinned, including the case where `τ_c` is dropped, by
`test_algorithm_1_selection_rule_truth_table`.

---

## 4. The geodesic baseline

Not from the paper — it is PPO_SR.md section 5's second baseline, and the sharpest test of
whether SR is worth anything, because it gives the agent the obstacle geometry *directly*.

**Reward.** `r_t = d_geo(x_{t−1}, g) − d_geo(x_t, g)`, per step.

**How `d_geo` is computed.** `ppo_sr/rewards.py::GeodesicDistance` wraps the project's
existing `envs/planner.py::MazePlanner`, which runs **multi-source Dijkstra on an
8-connected regular grid** (200×200 over the maze bounding box, ~3 cm cells) seeded from
every free node within `δ` of the goal. Three `PlannerConfig` settings are load-bearing
and are *not* the planner's defaults:

| setting | value | why |
|---|---|---|
| `clearance_weight` | **0.0** | The planner's default (4.0) charges extra for hugging walls, which makes its output a clearance-*preferring cost*, not a shortest path. Zero collapses the per-node multiplier to 1.0 and recovers a true geodesic. |
| `ball_radius` | 0.10 | Kept non-zero on purpose: nodes closer than this to a wall leave the free set, so the result is the geodesic available to the **point mass**. A gap the ball cannot enter is not a path. |
| `goal_radius` | `δ` = 0.45 | Multi-source seeding over the whole success ball, so `d_geo == 0` on **exactly** the environment's own success set and the shaping term cannot disagree with termination. |

**How obstacles are handled.** Walls come from `envs/continuous_constraints.py::_wall_boxes`,
which reads `maze.maze_map` and emits one axis-aligned box per wall cell; the free set is
every grid node farther than `ball_radius` from all of them.

> **A bug this created, and the reason it is called out here.** `_wall_boxes` did
> `np.asarray(maze.maze_map)`. Our maps contain the `"r"`/`"g"` start/goal markers, which
> makes that a **string** array, so `grid[r, c] == 1` was False for every cell and the
> function returned **zero walls**. The planner would then have planned over an empty
> maze — silently making "geodesic distance" *identical to Euclidean distance*, which is
> precisely the outcome PPO_SR.md section 5 forbids, with no error and no obvious symptom.
> Every stock gymnasium-robotics map is all-integer, which is why it had never bitten.
> Fixed (`dtype=object` + `str(cell) == "1"`, verified byte-identical on the stock Large
> map) and pinned by `test_wall_boxes_sees_walls_through_the_rg_markers`.

**Mapping continuous positions to the grid.** Nearest-node lookup by arithmetic indexing
on the uniform grid: `c = round((x − x0)/dx)`, `r = round((y − y0)/dy)`, clipped to bounds.
`MazePlanner.to_cell`'s two `searchsorted` calls cost 32 µs; this costs **0.8 µs**, and it
is called once per episode on the whole `(T+1, 2)` position array rather than per step.
Non-finite entries (a sample inside an inflated wall, or a sealed pocket) are replaced by
the largest finite cost-to-go plus the straight-line residual — strictly worse than any
reachable state, still ordered, still finite, so GAE cannot be poisoned by an `inf`.

**Exact or approximate: approximate, three ways, all bounded.**

1. **Grid discretisation** at 200×200 over a ~10-unit map — ~3 cm.
2. **8-connectivity** overestimates a true Euclidean geodesic by the standard octile
   anisotropy, up to ~8% on a pure diagonal.
3. **Cell-centre seeding** (see the caching note below): the field is seeded at the goal
   *cell centre* rather than at the jittered goal, displacing the seed by up to 0.35.
   Measured: absolute distances shift by ≤ 0.32 world units against a field whose mean is
   7.2; and on the quantity that actually matters — the per-step *progress*, since a
   spatially constant offset cancels exactly in `d(prev) − d(cur)` — the error is **3–4%
   of a typical step's progress** at the mean and ≤ 33% at p95. The rare larger outliers
   sit where a 0.25 goal shift genuinely flips which corridor is shorter; that is a real
   discontinuity in the geodesic, not an artefact.

**Caching, and the unbounded-memory bug it avoids.** `MazePlanner.cost_to_go` keys its
cache on the goal rounded to 4 decimals. PointMaze jitters the goal **every episode**, so
that cache never hits: it would run one Dijkstra per episode and grow by 320 kB per entry
forever. The fix is exact at the key level rather than approximate:
`position_noise_range = 0.25` and `maze_size_scaling = 1.0`, so the jitter can **never**
carry the goal across a `±0.5` cell boundary — verified at all four corners of every goal
cell — and `maze.cell_xy_to_rowcol` recovers the goal cell exactly. The cache is therefore
bounded by the number of goal cells, which is **one** on our fixed-goal maps. Pinned by
`test_geodesic_cache_is_bounded_by_the_number_of_goal_cells` and
`test_goal_jitter_never_crosses_a_cell_boundary`.

**Computational overhead.** One Dijkstra per goal cell at construction: **~9 s** at
resolution 200 (including the planner's own clearance field), once per process, before
training starts. Then **O(1) per lookup**, one batched call per episode. During training
the measured per-iteration cost is indistinguishable from the other arms; the numbers are
in `docs/ppo_sr_results.md`.

**A property worth stating plainly.** At `γ = 1` the progress reward telescopes exactly to
`d_geo(s_0, g) − d_geo(s_T, g)`. So `geodesic_progress` is **the terminal geodesic
objective with a lower-variance estimator**, not merely a denser signal — the two are the
same objective. Pinned by `test_geodesic_progress_telescopes`.

---

## 5. How SR interacts with PPO

**PPO is not modified.** `ppo_sr/train.py`'s update block is a verbatim copy of
`ppo/train.py`'s: same clipped surrogate, same k3 approximate KL, same per-minibatch
advantage normalisation, same clipped value loss, same entropy sign, same gradient
clipping, same `target_kl` break. `ppo_sr` never imports `ppo.train` and never rebinds
anything in the `ppo` package; both are asserted by tests, alongside the repo's existing
"the `ppo/` diff removes zero lines" guard.

**All four arms run through one loop.** `args.sr.reward_mode` is the only thing that
differs. The environment, the collector, the network, the optimiser, GAE and the update
are shared code executed identically.

Three things had to be arranged around PPO rather than inside it:

### 5.1 Episodic, paired collection instead of fixed-length segments

`ppo/train.py` cuts rollouts every `num_steps`. SR's reward is a function of the *terminal*
state and of a *sibling episode*; neither exists inside a truncated segment. The paper says
so: *"our method does require that full-episode rollouts are sampled in between parameter
updates … and that experimental control over episode conditions (s0 and g) is available."*
`ppo_sr/collect.py` collects `num_envs / 2` complete sibling pairs per iteration.

Under `AutoresetMode.SAME_STEP` a sub-env that finishes is reset inside the same `step()`
call and immediately starts a new episode. Those transitions are **discarded**, but the
sub-env keeps being stepped with real policy actions — feeding it zeros would push the
shared `obs_rms` toward a "stationary ball" distribution the training data never contains.
`sr.csv::discarded_step_frac` is the honest measure of the compute tax that synchronised
paired collection imposes, and it belongs in any SR-versus-baseline cost claim.

### 5.2 GAE, unchanged, on ragged episodes

`RolloutBuffer` is fixed `(num_steps, num_envs)` and cannot hold ragged episodes, so it is
not used. **`ppo.buffer.compute_gae` is used unchanged** — asserted by identity in
`test_ppo_sr_uses_the_unmodified_compute_gae` — once per retained episode on `(T, 1)`
arrays with `last_value = 0` and `last_done = 1`. `last_done = 1` is precisely the paper's
*"Bootstrap Value: No"*: the terminal payout **is** the return, and bootstrapping past it
would double-count. `bootstrap_on_truncation` is therefore rejected by `SRArgs.finalize`
on **every** arm, not only the terminal ones, because the arms must share their PPO
settings and two of the four cannot have it on.

Minibatching uses `np.array_split` over a fresh permutation, because the batch size varies
per iteration (episodes have different lengths, and SR's acceptance rule discards some).
That is still an exact partition with chunks differing in size by at most one — the same
property `RolloutBuffer.minibatches` is tested for.

### 5.3 The anti-goal-conditioned critic

Paper: *"we include the state `s_t`, episode goal `g`, and anti-goal `ḡ` as inputs to the
critic network `V`; the policy `π` sees only `s_t` and `g`."*

`ppo_sr/core.py::SRActorCritic` does this by **composition**, the pattern `ppo_lag/`
already established here: an unmodified `ppo.core.ActorCritic` is instantiated and used for
acting, and the anti-goal critic is a separate trunk of identical width, depth, activation
and initialisation gains, differing only in that its input is two dimensions wider.

Three consequences that are easy to get wrong:

* **Construction order is load-bearing.** `ppo/core.py` builds its critic *before* its
  actor, and both draw from the global torch RNG through `layer_init`'s orthogonal
  initialisation. So the composed `ActorCritic` is built **first**, with arguments that do
  not depend on `use_anti_goal`. Otherwise the SR arm's *actor* would start from different
  weights than the baselines' at the same seed, and the four arms would differ at
  initialisation by something other than the reward. Pinned by
  `test_actor_init_is_identical_with_and_without_the_anti_goal`.
* **"Off" means never constructed.** The baseline arms get no SR critic at all, following
  this repo's convention. An SR critic fed zeros would not be equivalent: an orthogonal
  draw on an `(64, obs+2)` matrix is not the `(64, obs)` draw with two zero columns
  appended.
* **Values are computed after relabeling, and this is still on-policy.** `ḡ` does not exist
  during the rollout, so `V(s, g, ḡ)` is filled in by a second `no_grad` pass at relabel
  time. No optimiser step happens in between, so that pass uses exactly the parameters
  that were current during collection. The stored **log-probabilities are unaffected in
  principle**, because the actor never sees `ḡ` — which is why PPO's ratio invariant
  (`exp(new_logp − old_logp) == 1` before the first gradient step) survives SR untouched,
  and is verified to 1e-8 in a live run by `test_ratio_is_exactly_one_before_any_gradient_step`.

  The honest caveat: the acceptance rule is a *self-selected* subsample, so the buffer's
  distribution is `π_old` filtered by a data-dependent event. That is the paper's
  deliberate design, not an accident, but "on-policy" holds with respect to the filtered
  distribution. `sr/accept_rate_c` is logged so a degenerate filter is visible.

The anti-goal is normalised with the **goal's** observation statistics (`obs[2:4]` under
gymnasium's sorted-key flattening), so it reaches the critic in the same units as the goal
it is compared against.

### 5.4 What gets logged, and why the curves are comparable

The environment still emits its own raw sparse `{0, 1}` reward; the shaped reward is
computed post hoc in `ppo_sr/rewards.py` and never enters the env. So
`episodes.csv::episodic_return` and `is_success` record **the same quantity on every
arm**, and the four learning curves can be overlaid even though the four training rewards
cannot. Shaped returns and every SR-specific series go to `sr.csv` instead. This is the
same separation `CLAUDE.md` demands for cost ("do not fold cost into the reward").

`RecordEpisodeStatistics` could not be reused for the episode accounting: it would include
the discarded post-autoreset episodes, and separately, `SyncVectorEnv.reset` *pops*
`"reset_mask"` out of `options` before the statistics wrapper checks for it, so a partial
reset zeroes every env's counters. `ppo_sr` therefore does its own accounting and
synthesises the payload `Logger.log_step_infos` expects.

### 5.5 SR debug logging (PPO_SR.md section 12)

Gated on `sr.log_pairs`. `sibling.csv` gets **one row per pair** — never per timestep,
which `CLAUDE.md` records costing 55% of wall clock on short episodes:

`global_step, iteration, pair_index, d_a, d_b, closer, rho, antigoal_c_x, antigoal_c_y,
antigoal_f_x, antigoal_f_y, kept_closer, kept_farther, r_closer, r_farther, success_a,
success_b`

`sr.csv` gets one aggregate row per iteration, including `accept_rate_c`,
`rho_p25/p50/p75`, `terminal_reward_mean/std`, `frac_reward_zero`, `discarded_step_frac`
and a `collect / reward / update` seconds breakdown for the computational-overhead
question.

---

## 6. Reproduced directly from the paper

| | where |
|---|---|
| The sparse reward, Eq. 1 | `rewards.py::episode_reward`, mode `sparse` |
| The naive shaped reward `r̃`, Eq. 2 | mode `euclid_terminal` |
| The self-balancing reward `r'`, Eq. 3, including the `min[0, ·]` | mode `sr` |
| Sibling rollouts: two trajectories, same policy, same `s0`, same `g` | `collect.py`, paired seeding |
| Mutual relabeling, `ḡ ← m(s_T^sibling)` | `collect.py::relabel_and_select` |
| Closer/farther by terminal distance to the goal | same |
| `τ_f` always retained; `τ_c` retained iff `d(s_T^c,s_T^f) < ε` or `τ_c` reached the goal | same |
| Critic `V(s, g, ḡ)`; policy `π(a\|s,g)` | `core.py::SRActorCritic` |
| Terminal-only reward with **no value bootstrap** | `train.py`, `last_done = 1` |
| `γ = 1.0`, `gae_lambda = 0.98`, `ent_coef = 0.025` (Table 1, point maze) | `configs/ppo_sr/*.yaml` |
| PPO as the on-policy algorithm `A` | `ppo/`, unmodified |

---

## 7. Adaptations forced by our environment

Every one of these is a difference between the paper's 2D point maze and PointMaze, not a
tuning choice, and each applies **identically to all four arms**.

| # | paper | here | why |
|---|---|---|---|
| 1 | `δ = 0.15` | **`δ = 0.45`** | PointMaze's success radius is hardcoded at 0.45 in `maze_v4.py::compute_terminated` with no kwarg. A smaller `δ` would create states that terminate the episode and log `is_success = 1` while the reward pays them as a failure — the training signal and the reported metric would mean different things. `SRArgs.finalize` warns if `δ < 0.45` is set anyway. |
| 2 | horizon 50 | **horizon 250** | The paper's mover acts on its position; PointMaze is a MuJoCo force-controlled double integrator (`frame_skip = 1`, `timestep = 0.01`) where a unit action adds ~0.235 to the velocity per step and position advances by `velocity × 0.01`. Displacement grows as ~`0.0012·t²`, so crossing our maps costs **94–129 steps even for the near-optimal geometric planner**. `frame_skip` is hardcoded by `PointEnv` and cannot be raised through `gym.make`; `maze_size_scaling` cannot be lowered either, because the 0.45 success radius does not scale with it. 250 is ~2× the worst planner time and is the **same on all three maps**. |
| 3 | 3×128 ReLU | **64-64 tanh** | PPO_SR.md section 3 forbids changing the network, and `ppo/core.py` hardcodes depth and activation. |
| 4 | lr 1e-3, 0.999-per-epoch decay | **3e-4, linear anneal** | The repo's validated PointMaze setting. The paper's pair is a different schedule, not a transplantable constant. |
| 5 | `ε = 5.0` | **`ε = 2.25`, measured** | `ε` is in world units and its job is to be comparable to the sibling separation `ρ` on *this* map. Measured with `scripts/sr_calibrate.py` (fresh policy, 32 pairs): `ρ` median 2.24 / 1.76 / 2.83 on easy / medium / hard. The paper's 5.0 would accept `τ_c` on 100% / ~95% / 75% of pairs — i.e. switch Algorithm 1's filtering off almost entirely. One shared value near all three medians, so `ε` is not a fourth thing varying across the ladder. |
| 6 | `d` may be L1 or L2 (footnote 1) | **L2 throughout**, including for `ρ` and the anti-goal term | The anti-goal is an arbitrary point, not a goal cell, so a geodesic field seeded there would have to be recomputed per pair with an unbounded cache. The paper uses a plain metric here too. |
| 7 | fixed maze, start and goal | **fixed start and goal cells, ±0.25 jitter** | PointMaze's own reset noise; disabling it is not exposed. |
| 8 | — | **`normalize_obs = True`** | Mandatory on PointMaze (`CLAUDE.md`): positions run to ±4 and velocities to ±5 in an unbounded Box, and fed raw into `tanh` they saturate the first layer. Applied to all arms. |

**Consequence of #2 that should not be buried.** At `gae_lambda = 0.98` over a 250-step
horizon, the terminal payout reaches `t = 0` with weight `0.98²⁴⁹ ≈ 0.007`; at the paper's
horizon of 50 the corresponding weight is `0.98⁴⁹ ≈ 0.37`. Credit assignment therefore
leans far harder on the critic here than it does in the paper. `λ` is kept at the paper's
value rather than rescaled, so this is a stated property of the reproduction and a
candidate explanation for any difference in result — not something silently tuned away.

---

## 8. Implementation assumptions

1. **Success is derived from raw geometry**, `‖s_T − g‖ ≤ 0.45`, rather than read from
   `info["success"]`. The two agree by construction (it *is* the env's test), and deriving
   it keeps the reward's success set and the logged success rate the same quantity.
2. **The dense arms carry no success bonus.** PPO_SR.md sections 4 and 5 are taken
   literally. Success remains strictly optimal under both: `euclid_dense` pays a negative
   amount every step and reaching the goal terminates the episode, truncating the sum;
   `geodesic_progress` telescopes to `d_geo(s_0) − d_geo(s_T)`, maximised at
   `d_geo(s_T) = 0`, which holds exactly on the success set.
3. **The selection rule applies only to SR.** The baselines keep every episode.
4. **The `ActorCritic`-shaped critic in an SR checkpoint is untrained.** Under
   `use_anti_goal` its output is discarded in `get_action_and_value`, so it carries no
   gradient and remains at its orthogonal initialisation. `scripts/eval.py` only calls
   `act()`, which is actor-only, so this is harmless there — but the checkpoint records
   `critic_is_stale: true` so nobody reads a value out of it. The trained critic is saved
   separately under `sr_critic`.
5. **One geodesic field set per process**, built from sub-env 0's maze and shared. The
   geometry is identical across sub-envs and read-only.
6. **Sibling pairs are re-seeded as a whole batch each iteration**, not per pair. A partial
   reset would be cheaper (no barrier waiting for the slowest pair) but
   `RecordEpisodeStatistics` mishandles `reset_mask`, and with a fixed horizon and few
   successes the barrier costs nothing — `discarded_step_frac` measures exactly how much,
   and it is reported.
7. **The evaluation collision metric is MuJoCo's own contact count.** On PointMaze the ball
   always rests on the floor, so `data.ncon == 1` is the no-contact state and `ncon > 1`
   means a wall contact. A geometric proxy (distance to the nearest wall box ≤ 0.11) is
   recorded alongside; the two agree on 96.8% of steps in a random rollout.

---

## 9. Reproducing

```bash
python scripts/make_sr_configs.py                 # regenerate the 12 arm configs
python -m pytest tests/test_ppo_sr.py -q          # 34 fast tests
python -m pytest tests/test_ppo_sr.py -q -m slow  # 5 subprocess tests

python scripts/sr_calibrate.py --maze hard --pairs 64          # how epsilon was chosen
python scripts/sweep.py --configs 'configs/ppo_sr/sr_*.yaml' \
    --seeds 1 2 3 4 5 --jobs 6 --trainer ppo_sr.train

python scripts/eval_sr.py --runs 'runs/*sr_*__sr__*' --episodes 500
python scripts/plot_sr.py --all --out figures/ppo_sr_curves.png
python scripts/plot_sr_trajectories.py --maze hard
```
