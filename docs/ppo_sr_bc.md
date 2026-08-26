# BC → PPO-SR — implementation notes (branch `PPO_SR_BC`)

Results live in `docs/ppo_sr_bc_results.md`. The frozen Sibling-Rivalry baseline this is
measured against is snapshotted in `docs/ppo_sr_bc_baseline.md`.

---

## 1. What this is, and what it deliberately is not

**The question.** PPO-SR reaches the goal and scrapes the walls doing it: 41.2% of steps in
MuJoCo wall contact on the medium maze with *every* episode touching a wall, 29.3% on hard.
Does initialising it from behavioural cloning on collision-free planner demonstrations
remove the contact without costing the success rate?

**Track A — the only track in this document — changes nothing about the problem.** Same 8-d
observation, same three mazes, same reward modes, same PPO hyperparameters, same horizon.
The single new capability is `init_from`: load a BC actor into `SRActorCritic` before the
first rollout. `configs/ppo_sr/bcsr_<maze>_<arm>.yaml` differs from
`configs/ppo_sr/sr_<maze>_<arm>.yaml` in `init_from` and `exp_name` and **nothing else**,
which `tests/test_ppo_sr_bc.py::test_bc_arms_differ_from_their_scratch_twin_in_exactly_one_field`
checks mechanically.

Consequently the PPO and PPO-SR arms are the **existing runs**, reused rather than retrained.
That is only legitimate because `init_from: ""` leaves the code path identical, which is
itself a test.

**Track B (obstacle-aware observation, unseen-maze generalisation) is not in this document.**
It changes what the policy can see and therefore answers a different question. Its results
must never be merged into Track A's table.

## 2. The one algorithmic addition

`SRActorCritic.load_bc(path)` — `ppo_sr/core.py`. Three properties, each load-bearing:

* **`strict=True` on `self.ac`.** A non-strict load would silently accept a partial match and
  the run would report "initialised from BC" while starting from a half-random policy.
* **`sr_critic` is left at its orthogonal initialisation.** Not an oversight — forced. Under
  `use_anti_goal` the trained critic takes `obs_dim + 2` inputs (state, goal, **anti**-goal),
  and no BC checkpoint contains such a thing: the anti-goal does not exist until two siblings
  have finished, which is a property of the rollout, not of the demonstration set.
* **Cross-observation loading raises.** An 8-input Track A checkpoint cannot enter an
  obstacle-aware actor, because the first layer's shape disagrees. That is the guard against
  mixing tracks, and it is tested so nobody later "fixes" it with `strict=False`.

`ppo_sr/train.py` gains an `if args.init_from:` block between agent construction and optimizer
construction. It runs once, before the first rollout, and touches nothing the update loop
reads — no reward, no sibling pairing, no anti-goal, no advantage, no schedule.

### The asymmetry that is a real confound

`bc/train.py --fit-value` can pretrain a critic for the plain-PPO arm. For the SR arm it
cannot, because the trained critic is `sr_critic`. To keep `BC → PPO` and `BC → PPO-SR`
comparable, **both use actor-only initialisation in the headline table**, so the asymmetry
cancels rather than favouring one arm. It is stated here rather than absorbed silently.

### Why the obs_rms restore is duplicated, not factored out

On a `normalize_obs` env the observation statistics **are** part of the policy: weights fitted
against one normalisation and then fed another compute a different function, with no error
raised. So `init_from` restores BC's statistics alongside its weights.

`ppo.utils.load_init_checkpoint` already does this, but it calls `agent.load_state_dict` on the
*whole* agent, which cannot work for an `SRActorCritic` (keys are `ac.*` plus `sr_critic.*`).
Extracting the obs_rms half into a shared helper would mean **editing lines inside `ppo/`**, and
`tests/test_ppo_sr.py:133` pins `git diff -U0 -- ppo/` to zero removed lines. `ppo_lag/train.py`
faced the identical choice and duplicated; this follows it.

## 3. The blocking bug found on the way in

`bc/train.py` hardcoded `args.env_kwargs = {"continuing_task": False}`.

On the `ppo_sr` mazes the **layout lives entirely in `env_kwargs["maze_map"]`** — the `-Large-`
in `PointMaze_Large-v3` is cosmetic, only the reward type comes from the id — and the horizon
is 250 rather than the registered 800. So every BC checkpoint was rebuilt on the **stock
PointMaze_Large layout** at evaluation time: a different maze, a different horizon, and a
completely plausible-looking success rate.

Fixed in three places: `DatasetMetadata` gained an `env_kwargs` field, `scripts/gen_demos.py`
records it, and `bc/train.py` layers it over `continuing_task`. `DemoDataset.load` now filters
the metadata dict to declared fields so the eight datasets written before the field existed
still load. Regression-tested in `tests/test_ppo_sr_bc.py`.

## 4. The demonstrator had to be recalibrated

`scripts/gen_demos.py` works on an SR config unchanged, because `generate()` reads `env_id`
and `env_kwargs` with a raw `yaml.safe_load` and ignores the `sr:` block.

At the shipped `PlannerConfig` defaults the expert **failed the collision gate on medium**:
1.000 success but **0.810 of episodes in MuJoCo wall contact**, minimum clearance 0.065 against
a ball radius of ~0.095. The medium map's pillar row leaves one-cell passages; the planner is
content to hug at `prefer_clearance = 0.35` inside a 1.0-wide gap, and pure-pursuit overshoot at
`speed = 10` closes the remaining margin.

A grid over `(lookahead, speed, clearance_weight, prefer_clearance)` at 20 episodes found the
decisive variable to be **`prefer_clearance` alone**, and `0.45` — the passage centreline — fixes
it at no cost:

| maze | `prefer_clearance` | success | collision (ep) | collision (step) | steps | min clearance |
|---|---|---:|---:|---:|---:|---:|
| easy | 0.35 | 1.000 | 0.000 | 0.00000 | 101.2 | 0.255 |
| easy | **0.45** | 1.000 | 0.000 | 0.00000 | 101.2 | 0.255 |
| medium | 0.35 | 1.000 | **0.810** | 0.01229 | 119.6 | 0.065 |
| medium | **0.45** | 1.000 | **0.000** | 0.00000 | **116.8** | 0.156 |
| hard | 0.35 | 1.000 | 0.000 | 0.00000 | 125.2 | 0.135 |
| hard | **0.45** | 1.000 | 0.000 | 0.00000 | 127.0 | 0.228 |

100 episodes each, exact MuJoCo `data.ncon > 1`. Medium gets *shorter* paths as well as safer
ones. `0.45` is applied **uniformly across mazes**, so the demonstrator is not a per-map free
variable. `--prefer-clearance` and `--lookahead` are now `gen_demos.py` flags.

`ControllerConfig`/`PlannerConfig` defaults are **unchanged**, so every week-3 dataset stays
reproducible; the new value is passed explicitly and recorded in the dataset metadata.

## 5. The demonstrations are one route, and that decided the dataset size

`scripts/demo_diversity.py` exists because each SR maze carries exactly one `r` and one `g`
cell, jittered ±0.25, and the planner is deterministic given (start, goal). The null hypothesis
is that 800 episodes is 800 copies of one path.

It is. Measured on the 100-episode pilots — coverage, trajectory-shape PCA dimensionality and
an agglomerative cluster count, each recomputed on prefixes of 10 / 25 / 50 / 100 episodes:

| maze | n=10 | n=25 | n=50 | n=100 |
|---|---|---|---|---|
| medium, free-area coverage | 0.155 | 0.184 | 0.206 | 0.215 |
| medium, distinct routes | 4 | 3 | 3 | 3 |
| hard, free-area coverage | 0.058 | 0.083 | 0.085 | 0.087 |
| hard, distinct routes | **1** | **1** | **1** | **1** |

Flat by n≈25–50 on every statistic; hard is literally a single route. **The Track A dataset is
fixed at 100 episodes** and generating 800 was skipped as measurably worthless.

Track A's start/goal distribution cannot be widened either: adding reset or goal cells would
change `unique_reset_locations` / `unique_goal_locations`, i.e. change the task, and break
comparability with the frozen baseline. **Demonstration diversity is capped by design here.
It is a free variable only in Track B**, which is one of the reasons Track B exists.

### The clearance histogram, and what it means for what BC can learn

The expert's per-episode minimum clearance never approaches the wall:

| maze | min | decile 0–100 |
|---|---:|---|
| medium | 0.156 | 0.156 · 0.158 · 0.159 · 0.160 · 0.165 · 0.166 · 0.168 · 0.189 · 0.217 · 0.244 · 0.254 |
| hard | 0.228 | 0.228 · 0.235 · 0.237 · 0.239 · 0.241 · 0.243 · 0.243 · 0.245 · 0.246 · 0.248 · 0.252 |

Contact is at 0.11, so **the demonstration set contains no near-wall states at all**. This
matches week 3's measured coverage rule (`WEEK3_FINAL_RESEARCH_AUDIT.md` §8): expert-only data
on all-walls contained zero near-wall states, and supplying them halved the constraint cost.

The consequence is specific and should be read into the results: BC can teach a **wide-berth
route**, which is exactly what should reduce collisions, but it cannot teach **recovery** —
what to do once the policy has drifted next to a wall, which is the regime PPO-SR currently
occupies for 41% of its steps. If the results show collisions falling but not to zero, absence
of recovery coverage is the first hypothesis, and `gen_demos --mode noisy` (aware planner plus
action noise) is the designed remedy, to be run as a separately-reported arm rather than folded
into the primary dataset.

## 6. BC epochs were selected, not guessed — on a seed disjoint from the reported one

At the repo-default 60 epochs BC scored 1.000 on hard and **0.557 on medium**. That turned out
to be undertraining, not a representational limit. Model selection used **200 rollouts at
`--seed 7`**; every number reported in the results uses **500 rollouts at `--seed 0`**, and demo
seeds start at 100000, so the three sets are disjoint and nothing is tuned on the reported set.

| maze | epochs | val MSE | success (sel.) | collision (ep) | min clearance |
|---|---:|---:|---:|---:|---:|
| medium | 60 | 0.01848 | 0.580 | 0.475 | 0.124 |
| medium | 200 | 0.01290 | 0.770 | 0.295 | 0.135 |
| medium | 600 | 0.01268 | 0.875 | 0.150 | 0.153 |
| medium | **1500** | **0.01105** | **0.965** | **0.040** | 0.167 |
| medium | 3000 | 0.01202 | 0.960 | 0.040 | 0.174 |
| hard | 60 | 0.00910 | 1.000 | 0.000 | 0.261 |
| hard | 200 | 0.00636 | 1.000 | 0.000 | 0.280 |
| hard | 600 | 0.00450 | 1.000 | 0.000 | 0.256 |
| hard | **1500** | **0.00424** | **1.000** | **0.000** | 0.234 |

**1500 epochs**, applied to both mazes — BC's configuration must not be a per-map free variable
any more than the demonstrator's. Medium peaks there and 3000 is flat-to-worse; hard is
saturated throughout, so the shared value costs it nothing.

A note on the selection criterion: **validation NLL is the wrong one here.** It improves to
1500 and then *worsens*, because Gaussian NLL is dominated by `actor_logstd` shrinking, while
the quantity that governs rollout behaviour — the mean's fit, i.e. MSE — keeps improving.
Selecting on NLL would have stopped early for the wrong reason.

## 7. Protocol

**One BC checkpoint per maze, shared by all five RL seeds.** BC pretraining is a single offline
artifact; templating it per RL seed would confound BC's seed variance with the RL seed variance
the error bars measure. BC's own seed spread is reported separately from seeds 0/1/2.

**Seeds.** Demonstrations 100000+; BC model selection `--seed 7`; all reported evaluation
`--seed 0` (which `eval_sr.py` maps to episode seeds `10000 + ep`). Disjoint by construction.

**Splits.** `bc/train.py::episode_split` splits by **episode**, not transition. Each Track A arm
has exactly one map, so a map-level split is not applicable and none is claimed; the held-out
axes are the 10% validation episodes and the disjoint evaluation seeds. Map-level splitting is a
Track B property.

**Metrics.** `scripts/eval_sr.py` reports success, collision-step rate and collision-episode
rate (exact, from MuJoCo `data.ncon > 1`, with the geometric proxy alongside), path length,
episode length, final distance, and — added here — **minimum obstacle clearance**, per-episode
minimum plus deciles. Clearance is reported because a collision *rate* is a threshold crossing
and therefore blind above the threshold: two policies that never touch a wall can still differ
threefold in how close they come, and that margin is what a demonstration prior should buy.

The frozen PPO / PPO-SR runs were **re-evaluated, not retrained**, to obtain the clearance
column, since it did not exist when they were first scored.

## 8. Commands

```bash
make test-sr-bc          # the handoff spec
make demos-sr            # planner demonstrations, prefer_clearance 0.45
make diversity-sr        # the saturation curve that fixes the dataset size
make bc-sr               # BC, 1500 epochs, 3 seeds per maze
make sweep-sr-bc         # BC -> PPO and BC -> PPO-SR, medium + hard, 5 seeds
make eval-sr-bc          # 500-episode greedy eval
make eval-bc-only        # the BC baseline itself
make cases-sr-bc         # episode-matched PPO-SR vs BC -> PPO-SR, cases A-D
make viewer-sr           # the interactive replay artifact
make summarize-sr-bc     # the Section A table
make track-a             # all of the above, in order
```

Everything is CPU-only: `torch.cuda.is_available()` is False on this machine, `make` exports
`CUDA_VISIBLE_DEVICES=""` and the two-thread pin, the planner is pure NumPy plus `heapq`, and
parallelism is `scripts/sweep.py --jobs`.

## 9. One pre-existing test failure, fixed

`make test` was not green when this branch was cut. Five `slow` tests in
`tests/test_ppo_sr.py` — the four end-to-end arm runs and the ratio-invariant gate — shrank
the horizon with `--env_kwargs.max_episode_steps 25` but left `num_steps` at the config's
250. The shipped configs set `num_steps = horizon`, so `batch_size = num_envs * num_steps`
stayed at 4000 and `Args.finalize` rejected an 800/1600-step run as "zero updates" *before
`train()` was entered*. Fixed by passing `--num_steps 25` alongside; collection here is
episodic, so `num_steps` only feeds that derivation.

Unrelated to the BC work — the failure is in config parsing — but it was red, so it is fixed
and noted. **532 tests now pass**, and `git diff -U0 -- ppo/` still has zero removed lines.

---

# TRACK B — the obstacle-aware observation

Results in `docs/ppo_sr_bc_results_b.md`. Everything below is Track B; Track A above is
untouched by it, and no checkpoint crosses the boundary.

## 10. The observation

`envs/lidar.py`. 16 wall-range rays appended to `obs["observation"]`, giving
`obs[0:8] pos|goal|pos|vel | obs[8:24] rays`. Normalised to [0, 1] over a 2.0-unit
horizon, so no map scale enters the feature. `frame: world` by default; `frame: goal`
(ray 0 aimed at the goal) is implemented and untested.

**Appended, never inserted as a Dict key.** gymnasium flattens a Dict in sorted key order,
so a key named `lidar` would sort between `achieved_goal` and `desired_goal` and shift
everything after it. Following `envs/continuous_constraints.py`'s precedent has a large
payoff: **`PlannerPolicy` works unchanged**, because it reads only `obs[0:2]`, `[2:4]`,
`[6:8]`. Track B needed no new demonstrator.

### The geometry bug the tests caught

The agent is a MuJoCo **sphere** of radius 0.1 and walls are AABBs, so the region its centre
cannot enter is the Minkowski sum of a disc and a box: a rectangle inflated by `r` on each
axis **with quarter-disc corners**.

The first implementation cast against the AABB inflated on *both* axes and took `min` with
the corner circles. That is wrong in a way that looks conservative and is not: the
fully-inflated box lies strictly *inside* the true swept region at the corners, so it always
won the `min` and the circles never mattered. It reported obstacles up to
`r(√2−1) ≈ 0.041` units **nearer than reality, exactly at corners** — where contacts happen.

Correct construction: two **cross-shaped** slabs (inflated on one axis each) plus four corner
circles. `tests/test_lidar.py::test_the_corner_is_a_quarter_disc_not_an_inflated_rectangle`
pins it against the analytic answer, and a brute-force sweep checks every ray against a
definition that does not share the algebra.

## 11. The maze bank

`scripts/make_test_mazes.py` → `ppo_sr/test_mazes.py` (generated, committed, reviewable),
`figures/ppo_sr_test_mazes.png`, `figures/ppo_sr_bank_traps.png`.

**Eight structural families rather than random wall density**: comb, pillars, spiral, rooms,
serpentine, perfect (DFS-carved), braided, bottleneck. Random density produces mazes that are
statistically varied and uniformly easy — "walk toward the goal, sidestep twice". The effect
this project measures is a *local optimum of the distance reward*, which is a property of
topology and of a (start, goal) **pair**, not of density.

**Trap ratio, defined operationally.** Walk the free-cell graph greedily downhill in
straight-line distance to the goal. If the walk halts before the goal, that cell is a decoy
tip and `trap = geodesic(tip, goal) / euclid(tip, goal)`. This reproduces by construction the
1.6× and 5.3× that `ppo_sr/mazes.py` quotes for its hand-built maps.

**Multiple start/goal cells, chosen not sampled.** Track A's maps carry one `r` and one `g`,
which buys sharpness and costs all diversity — the whole task variation is a 0.5 × 0.5 jitter
box at each end. Sampling uniformly over free cells would restore diversity and destroy the
decoy structure, since most pairs in most mazes have no trap. So each maze gets several `r`
and several `g` **selected to maximise the fraction of trapped pairs**, and every pair's ratio
is recorded so results can be stratified by it.

| | Track A | Track B bank |
|---|---|---|
| maps | 2 hand-built | 30 generated |
| families | 1 | 8 |
| sizes | 5×8, 7×8 | 11 distinct, 5×8 → 11×12 |
| (start, goal) pairs | **2** | **233** |
| trap ratio | 1.6, 5.3 | 1.0 – 7.0 |
| split | none | 20 / 5 / 5 **by map** |

**Every maze is validated in the real environment.** Cell-graph reachability is necessary and
not sufficient — the ball has radius 0.1 and the planner refuses gaps it cannot fit. Each
(start, goal) pair is replayed with the actual `PlannerPolicy` in actual MuJoCo through
`reset(options={"reset_cell", "goal_cell"})`, and pairs that fail are removed by dropping
markers greedily.

Two bugs here, both silent:

* **Whole-maze rejection discarded 99% of candidates** (643 of 900 attempts "planner
  failed") because one bad pair condemned an otherwise good maze, and which pairs got tested
  was luck — validation sampled pairs at random. Testing every pair explicitly and dropping
  markers took acceptance from **0.8% to 64%**.
* **`to_maze_map` wrote starts then goals**, so a cell serving as both lost its reset marker.
  One maze emerged with four `g` and **zero `r`**, which gymnasium-robotics asserts on at
  construction. Starts and goals are now forced disjoint, with an assertion at emission.

## 12. Multi-maze training

`SRArgs.maze_bank`. When non-empty, sibling **pair** `p` gets `bank[p % len(bank)]` — by
pair, not by sub-env, so both members of a pair share a map *and* a seed and
`_assert_pairs_match` still holds. `num_envs` is derived as `2 × len(bank)` and `finalize()`
refuses a bank larger than the pair count rather than letting some maps never be visited.
Empty bank ⇒ byte-identical to Track A. This is an environment-distribution change, not a
learning-rule change — the category the week-3 audit classes as PPO-preserving.

## 13. The demonstrator needed recalibrating, and the answer inverted

At Track A's settings the expert failed the collision gate on 13 of 30 maps (1.8% of
episodes). In Track A `prefer_clearance` was decisive and `lookahead` irrelevant; here it is
the reverse — **`lookahead 0.7 → 0.45` took the worst maps to exactly zero** at unchanged
speed and clearance.

The reason is structural: Track A's `medium` has straight one-cell passages where the failure
is *wall-hugging*; Track B's `braided`/`perfect` maps have sharp turns in one-cell corridors
where the failure is pure-pursuit *corner-cutting*. Different geometry, different dominant
error, opposite fix. Final gate over all 30 maps: **5,000 episodes, success 1.0000,
collision 0.000000**, mean minimum clearance 0.295.

## 14. A near-miss worth recording

Regenerating the bank after the marker fix left 16 datasets from the *old* bank on disk, two
of which (`bottleneck_08`, `pillars_21`) had the **same name and different geometry**. BC
would have trained on the wrong maze for those, silently. The `env_kwargs` metadata added to
fix the Track A bug is what caught it — every dataset's recorded `maze_map` is now checked
against the live bank rather than trusted by filename.

`bc/train.py` also gained `assert_datasets_agree_on_the_observation`, refusing a mixture
whose members disagree on observation width or lidar config, so a Track A and a Track B
dataset can never be silently blended.

## 15. The attribution ablation

`bc.train --drop-lidar` truncates a Track B dataset back to 8 floats. Slicing the **same**
datasets rather than regenerating 8-d demonstrations is deliberate: it holds maps, pairs,
seeds, demonstrator and every recorded action exactly constant, so the only difference is
what the policy may see. Regenerating would re-roll the goal jitter and add a second variable
to an ablation whose entire purpose is to have one.

**This flag did not work when first written** — an edit aborted mid-way, `load_mixture` never
applied the truncation, and both checkpoints were 24-d. The tell was two arms agreeing to
three decimal places on every metric. Fixed; the checkpoint is now verifiably 8-input.

## 16. Commands

```bash
make test-lidar     # the ray-casting and maze-bank specs
make mazes-b        # generate + validate the 30-maze bank
make configs-b      # the four Track B arms
make demos-b        # planner demonstrations across the bank
make bc-b           # BC on the 20-map training mixture
make sweep-b        # 4 arms x 3 seeds, 3M steps
make eval-b         # every checkpoint on the 5 UNSEEN test maps
make track-b        # all of the above
```
