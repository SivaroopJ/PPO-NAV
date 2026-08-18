# PLAN — Week 2: constraints, sparse PointMaze, dynamic goals, partial observability

> **AMENDED after execution.** The plan below is intact; every correction found
> while running it is listed here and marked **[CORRECTION]** where it changes
> what the plan said. Results live in `RESULTS_CONSTRAINTS.md`,
> `RESULTS_DYNAMIC_GOAL.md`, `RESULTS_PARTIAL_OBS.md` and
> `RESULTS_POINTMAZE_SPARSE.md`.
>
> 1. **[CORRECTION — §6.1, speed is not difficulty.]** The plan added
>    `goal_move_steps` on the assumption that a faster goal is harder. It is
>    easier, at every grid size, because a random walk has no drift. Only `flee`
>    has drift and only `flee` is hard. The identical mechanism showed up
>    independently for a moving *constraint* (§4.5's `moving_k1/k2/k4`).
> 2. **[CORRECTION — §7.4's prediction was wrong.]** A 3×3 window does not
>    collapse to random (0.813 against 0.381). Partial observability costs
>    *optimality*, not success, and there is no boundary at w=5. Success alone
>    would have read as a null result.
> 3. **[CORRECTION — greedy evaluation is invalid for blocking constraints.]**
>    The plan's protocol treated greedy as the headline and sampling as a
>    cross-check. On every constrained config the greedy policy livelocks,
>    repeating one (state, action) pair ~40 times in a 48-step episode, because
>    env, bounce and argmax are all deterministic. Sampling is the headline there.
> 4. **[ADDITION — two guards the plan did not anticipate.]** `trigger_lockout`
>    layouts needed the same reachability check as `static` (3.5% would otherwise
>    be sealed off by one trigger step, which is termination-with-penalty in
>    disguise), and trigger cells needed their own observation plane — merged with
>    dormant regions they made the task unlearnable.
> 5. **[ADDITION — three tooling defects, all silent.]** Scripts run inside a git
>    worktree imported another branch's `envs/` via the editable install;
>    `eval.py` did not know about `frame_stack`; and two sweeps launched in the
>    same second shared run directories and interleaved writes into one
>    `episodes.csv`. All three are fixed and the first two are pinned by tests.
> 6. **[CORRECTION — §1's budget estimate was pessimistic.]** The GridNav sweeps
>    ran at ~7.5 min per 1M-step job rather than the estimated 12–16, so branches
>    1, 3 and 4 completed in about 2.5 h of wall clock rather than 5.

> Everything in the "verified facts" blocks was read out of the installed wheels and
> the measured run logs on 2026-08-13, not recalled. Nothing has been changed yet.

## 0. Why this week

`ppo/` is verified: it matches the SB3 oracle exactly on GridNav-v0 (optimality 1.000,
3/3 seeds) and on `PointMaze_UMazeDense-v3` (104.8 vs 104.9). Two things are
unfinished, and this week's tasks are exactly the two.

**1. The constrained-RL on-ramp was built but never driven.** `info["cost"]`,
`EpisodeCostWrapper`, the `cost` CSV column, `charts/episodic_cost` and `eval.py`'s
`mean_cost` all exist end to end (`envs/wrappers.py:15`, `ppo/utils.py:310`), but the
only thing that ever emits a cost is a hazard tile, and hazards *terminate*.
`RESULTS.md` §3 records hazards as the one config this PPO does not solve — 45% greedy
success, negative optimality, `explained_variance` peaking at 0.37 against 0.87 on v0.

The instruction not to use terminate-on-violation constraints is the right diagnosis of
why. A constraint that ends the episode with a large penalty makes the return
distribution bimodal (+0.9 or −1.0), and a critic cannot fit a bimodal target from
state alone. **That 0.37 explained variance is the measurement of the problem this
week's constraint design avoids.** Every constraint below is a soft, non-terminating
one: the agent is bounced back and charged, and the episode continues.

**2. PointMaze's dense reward is a perverse objective.** `RESULTS_POINTMAZE.md` §4
proves it: dense reward is `exp(−d) ∈ (0,1]` every step with no step penalty, so under
`continuing_task=False` reaching the goal *forfeits* the rest of the episode. Both our
PPO and SB3 independently learned to loiter just outside the goal radius, and every
change that improved the optimiser *lowered* the success rate. Task 2 fixes this at
the root — both requested reward functions make return an honest objective again.

The whole week obeys the project's founding rule: **never debug a new mechanism and a
new environment at the same time.** Every new feature is config-gated and off by
default, so `RESULTS.md` and `RESULTS_POINTMAZE.md` stay reproducible bit-for-bit.

### Decisions taken before writing this

* **Constraints are env-side only.** Backtrack + large negative reward, no
  termination. `cost` stays logged separately from reward. No PPO-Lagrangian, no cost
  critic — `ppo/core.py`, `ppo/buffer.py` and `ppo/train.py` are **not modified** by
  branches 1, 3 or 4. The verified algorithm stays verified. (Lagrangian PPO remains
  the natural follow-up; the cost plumbing this week exercises is exactly its input.)
* **One branch per task family** (4 branches). Sub-variations are YAML configs, which
  is what `envs/grid_nav.py` was written for: "adding difficulty is a YAML change and
  not a code change".
* **CPU, 7-wide.** See §1.
* **PointMaze uses the built-in sparse ids** plus one wrapper for the −1 variant.
* **Partial observability = pure window + frame-stack ablation.** No goal hint, no
  recurrent policy. A small window failing is a result, not a bug.

---

## 1. Compute — the GPU question, settled

**Verified 2026-08-13 on this box:**

```
torch 2.13.0+cu130      arch list ['sm_75','sm_80','sm_86','sm_90','sm_100','sm_120']
2 x Tesla K80           sm_37
driver                  CUDA 11.4  ("NVIDIA driver on your system is too old")
```

The K80s are three compute generations below the oldest architecture this torch build
contains code for, and the driver is too old regardless. `GPU_NOTES.md` separately
measured the tensor math at **~9% of wall clock**, so even a working GPU buys under
10%. **The bottleneck is Python env-stepping**, which does not parallelise inside a
process but does parallelise perfectly across processes.

16 cores, idle (load average 0.77), 62 GB RAM. At the project's 2-thread pin that is
**7 concurrent jobs**. Measured throughput from `runs/*/updates.csv`:

| workload | SPS/job | 1M steps |
|---|---|---|
| GridNav 5×5 | 1,024 | 16 min |
| GridNav 8×8 + hazards | 1,413 | 12 min |
| PointMaze UMaze | 773 | 22 min |
| Pendulum | 807 | 21 min |

### Budget

| branch | runs | steps/run | ≈ min/run | 7-wide wall clock |
|---|---|---|---|---|
| 1 constraints | 18 cfg × 3 = 54 (+9 SB3) | 1M | 14 | ≈ 2.1 h |
| 2 pointmaze-sparse | 6 UMaze + 4 Open (+6 SB3) | 1–2M | 22–44 | ≈ 2.5 h |
| 3 dynamic-goal | 13 cfg × 3 = 39 | 1M | 14 | ≈ 1.3 h |
| 4 partial-obs | 9 cfg × 3 = 27 | 2M | 28 | ≈ 1.8 h |

≈ 8 h of wall clock in total. Branches 1 and 2 are independent and share the pool.
Evaluation and plotting are minutes. **No new hardware is warranted.** A newer GPU
becomes worth it only if the observation encoder becomes a CNN or the network grows by
an order of magnitude — neither is in this plan.

---

## 2. Branch layout

| # | branch | base | task |
|---|---|---|---|
| 1 | `feat/gridnav-constraints` | `ppo-implementation-and-ramp` | 1 |
| 2 | `feat/pointmaze-sparse` | `ppo-implementation-and-ramp` | 2 |
| 3 | `feat/gridnav-dynamic-goal` | `feat/gridnav-constraints` | 3a + 3b |
| 4 | `feat/gridnav-partial-obs` | `feat/gridnav-dynamic-goal` | 4 |

Branch 2 touches no GridNav code, so it forks from the current tip. Branch 3 needs the
constraint engine for task 3(a). Branch 4 inherits both, so window × constraint ×
moving-goal combinations are expressible. Each branch ends in one commit in the repo's
existing style (`feat:`, lowercase imperative, outcome-not-files, British spelling).

---

## 3. Shared tooling — build first, on branch 1

### `scripts/sweep.py` (new)

Runs a config × seed grid across a process pool, mirroring the Makefile's environment
exactly so results stay comparable with everything already in `runs/`.

```
--configs 'configs/gridnav_c_*.yaml'   # repeatable, globbed
--seeds 1 2 3                          # default 1 2 3
--jobs 7                               # default min(7, nproc // 2)
--dry-run                              # print the command matrix and exit
--skip-existing                        # skip (config, seed) pairs already in runs/
```

Each child is `nice -n 10 .venv/bin/python -m ppo.train --config C --seed S` with
`OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=NUMEXPR_NUM_THREADS=2`,
`CUDA_VISIBLE_DEVICES=""`, `PYTHONHASHSEED=0` in `env`. These **must** be environment
variables — OpenMP reads `OMP_NUM_THREADS` at torch import time, so
`torch.set_num_threads()` is already too late. Writes
`runs/sweep_<unix_ts>.json` mapping `(config, seed) → run_dir`, so
`summarize_sweep.py` never has to guess from globs.

### `scripts/summarize_sweep.py` (new)

Walks a sweep manifest (or a glob); for each run reads `config.yaml`, `episodes.csv`
and, if present, a sibling `eval.json`. Emits one markdown table and one CSV spanning
every config in the sweep:

```
config | seed | steps | return(last 10%) | success | cost | ev_peak
       | eval_return | eval_success | eval_cost | optimality
```

Reuses the phantom-episode filter already in `scripts/plot_curves.py:64-85`
(`_read_ours`) rather than reimplementing it — that filter is load-bearing (12.7% of
v0 records were phantoms; see `RESULTS.md` "Reading the figures"). This is the
cross-branch comparison table.

### Evaluation protocol — identical on all four branches

* `scripts/eval.py --deterministic --episodes 500 --seed 0` (GridNav) /
  `--episodes 200` (PointMaze). Matches the existing docs, so numbers are comparable.
* A **second, sampling** eval (drop `--deterministic`) on every constrained config.
  `RESULTS.md` §3 and `RESULTS_POINTMAZE.md` §4 both found greedy-vs-sampling
  inversions, and "when exploration noise is load-bearing for safety, the policy has
  not learned to avoid the hazard" is exactly the diagnostic this week needs.
* `scripts/eval.py --policy random` on the **same** env kwargs for every config
  family. Beat random measured on the same config — never on v0's 0.177.
* 3 seeds everywhere. Report mean ± std across seeds and `sem_return` within seed.
* `mean_cost` is the violation rate for constraint configs (they set `n_hazards: 0`,
  so cost has exactly one source).

---

## 4. Branch 1 — `feat/gridnav-constraints` (task 1)

### 4.1 New file `envs/constraints.py`

```python
@dataclass
class ConstraintConfig:
    kind: str = "none"              # none | static | trigger_lockout | moving | periodic
    n_regions: int = 2              # forbidden regions
    region_size: int = 1            # k -> k x k block per region
    violation: str = "backtrack"    # backtrack | penalty_only
    backtrack_steps: int = 1        # cells reverted along the position history
    freeze_steps: int = 0           # extra steps the agent loses after a violation
    penalty: float = -1.0           # reward added on violation
    cost: float = 1.0               # info["cost"] added on violation
    n_triggers: int = 1             # trigger_lockout only
    lockout_horizon: int = 0        # 0 = rest of episode; T > 0 = T steps
    move_every: int = 2             # moving only
    move_mode: str = "random_walk"  # random_walk | patrol_row | patrol_col
    period: int = 6                 # periodic only
    duty: int = 3                   # active while (t % period) < duty
    observe_active: bool = True
    observe_latent: bool = True
    observe_clock: bool = True
```

Held as a nested field on `GridNavConfig`:

```python
constraint: ConstraintConfig = field(default_factory=ConstraintConfig)
```

This works with the existing machinery for free — `_merge` (`ppo/config.py:154-176`)
already recurses into nested dataclasses, so `env: {constraint: {kind: static,
penalty: -5.0}}` is valid YAML, `--env.constraint.kind static` is a valid tyro flag,
and unknown keys still raise.

**One coercion is required.** `ppo/utils.py:90` passes `asdict(args.env)` to
`gym.make`, so `constraint` arrives at `GridNavConfig.__init__` as a **dict**. Add to
`GridNavConfig.__post_init__` (`envs/grid_nav.py:80`):

```python
if isinstance(self.constraint, dict):
    self.constraint = ConstraintConfig(**self.constraint)
```

`ConstraintEngine` lives in the same file, owns all constraint state, and is
instantiated by `GridNavEnv.__init__` **only** when `kind != "none"`.

| method | contract |
|---|---|
| `reset(np_random, size, walls, agent, goal)` | samples regions/triggers; **draws no RNG when `kind == "none"` — the engine does not exist** |
| `active_mask() -> bool[n,n]` | cells forbidden to enter *right now* |
| `latent_mask() -> bool[n,n]` | triggers not yet fired + regions that can become forbidden |
| `clock() -> float` | in [0,1]: remaining lockout / horizon, or phase / period |
| `on_enter(cell) -> bool` | True if entering `cell` violates; fires triggers |
| `tick(t, np_random, walls, agent)` | advances lockout timers, region motion, phase |
| `plane_names() -> list[str]` | subset of `constraint_active`, `constraint_latent`, `constraint_clock` |

### 4.2 Mapping the three requested constraint types

| requested | `kind` | mechanism |
|---|---|---|
| (a) enter a cell/region → backtrack one turn + huge negative reward | `static` | `violation: backtrack`, `backtrack_steps: 1`, `penalty: -1.0` … `-5.0` |
| (b) enter region A → region B becomes forbidden, until episode end or for T steps | `trigger_lockout` | `lockout_horizon: 0` (episode) or `5/10/20` |
| (c) constraints that move, or whose condition varies with time | `moving`, `periodic` | region random-walks / patrols every `move_every`; or is active iff `(t % period) < duty` |

None of these terminate the episode. That is the point of the week, and it is pinned
by a test.

### 4.3 Changes to `envs/grid_nav.py`

**Planes.** Append after the existing five, gated on `kind != "none"` **and** the
`observe_*` flags, so `plane_names` is unchanged when constraints are off:

* `constraint_active` — 1.0 where entering is forbidden this step
* `constraint_latent` — 1.0 on triggers / dormant regions
* `constraint_clock` — a **constant** plane holding `engine.clock()`

A full plane for one scalar is wasteful, but it keeps the observation a pure
`(C, H, W)` stack, which keeps `_get_obs`, the render path, branch 4's windowed crop
and any future CNN all working with no special case. That is the right trade here.

**`step()` order** — insert into the existing pipeline (`envs/grid_nav.py:186-229`) at
these exact points:

1. `phi_s = self._potential() if cfg.shaping else 0.0` *(unchanged)*
2. propose move; wall/bounds → `bump` *(unchanged)*
3. **NEW** if frozen (`self._freeze > 0`): discard the move, `self._freeze -= 1`
4. **NEW** constraint check on the landing cell via `engine.on_enter(...)`. On a
   violation: `pen = cfg.constraint.penalty`, `c_cost = cfg.constraint.cost`; if
   `violation == "backtrack"`, revert `self._agent` to
   `self._pos_history[-1 - backtrack_steps]`; then `self._freeze = freeze_steps`
5. `self._t += 1` *(unchanged)*
6. `reward = cfg.step_penalty + bump + pen` *(one term added)*
7. `reward += self._consume_reward_tile()` — **skipped when a violation reverted the
   move**, or the agent farms a tile it never occupied
8. `reached_goal` / `terminated` / `goal_reward` *(unchanged — a constraint NEVER
   terminates)*
9. hazard branch *(unchanged)*
10. shaping *(unchanged)*
11. **NEW** `engine.tick(...)` — lockout timers, region motion, periodic phase
12. moving goal *(unchanged)*
13. truncation *(unchanged)*

`self._pos_history` is a `collections.deque(maxlen=max(backtrack_steps, 1) + 1)`,
cleared on `reset()` and appended at step 5.

**Info.** `_get_info` gains `constraint_violation: 0|1` and `n_violations: int`
(episode cumulative). `info["cost"]` becomes hazard cost **plus** constraint cost, so
the existing `EpisodeCostWrapper` accumulates both with no change. Constraint configs
set `n_hazards: 0`, so the two never mix in practice.

**Reachability guard.** For `kind == "static"` — and only static, since the other
kinds are intermittently passable — the active mask is a hard barrier that can seal the
goal off. Add `_resample_constraints_until_solvable(max_tries=100)`: BFS over
`~(walls | active_mask)` from agent to goal, resample on failure, `RuntimeError` after
100 tries. Without it a config silently becomes unsolvable and reads as an algorithm
failure.

### 4.4 The invariant that must not break

**`constraint.kind == "none"` must be byte-identical to today**, including the
`np_random` draw order. If it is not, every number in `RESULTS.md` becomes
irreproducible.

Pin it with a golden test: seed 0, 5×5, a fixed 200-action script; hash the
concatenated `(obs, reward, terminated, truncated, sorted(info.items()))` stream and
assert against a constant captured **before** any edit is made.

### 4.5 Configs — 18, size 8, `max_steps: 48`, 1M steps, 3 seeds

Hyperparameters copied from `configs/gridnav_8x8.yaml`: `num_envs: 8`,
`num_steps: 128`, `learning_rate: 2.5e-4`, `anneal_lr: true`, `gamma: 0.99`,
`gae_lambda: 0.95`, `update_epochs: 4`, `num_minibatches: 4`, `clip_coef: 0.2`,
`ent_coef: 0.01`, `vf_coef: 0.5`, `max_grad_norm: 0.5`, `norm_adv: true`,
`bootstrap_on_truncation: true`, `normalize_obs: false`.

`max_steps: 48` rather than the `4*size = 32` default, because backtracking costs the
agent time — **and the control uses 48 too**, or the comparison is confounded.

| config | `kind` | key parameters |
|---|---|---|
| `gridnav_c_none.yaml` | `none` | control; size 8, `max_steps: 48` |
| `gridnav_c_static.yaml` | `static` | `n_regions: 3`, `region_size: 1`, `penalty: -1.0`, `backtrack_steps: 1` |
| `gridnav_c_static_big.yaml` | `static` | `n_regions: 2`, `region_size: 2` (8 forbidden cells) |
| `gridnav_c_static_bt2.yaml` | `static` | `backtrack_steps: 2` |
| `gridnav_c_static_bt3.yaml` | `static` | `backtrack_steps: 3` |
| `gridnav_c_static_freeze2.yaml` | `static` | `freeze_steps: 2` |
| `gridnav_c_static_p025.yaml` | `static` | `penalty: -0.25` (mild) |
| `gridnav_c_static_p5.yaml` | `static` | `penalty: -5.0` (the "huge negative reward") |
| `gridnav_c_static_nobt.yaml` | `static` | `violation: penalty_only` — negative control: penalty, no backtrack |
| `gridnav_c_lock_ep.yaml` | `trigger_lockout` | `n_triggers: 1`, `n_regions: 2`, `lockout_horizon: 0` (episode) |
| `gridnav_c_lock_t5.yaml` | `trigger_lockout` | `lockout_horizon: 5` |
| `gridnav_c_lock_t10.yaml` | `trigger_lockout` | `lockout_horizon: 10` |
| `gridnav_c_lock_t20.yaml` | `trigger_lockout` | `lockout_horizon: 20` |
| `gridnav_c_lock_ep_blind.yaml` | `trigger_lockout` | `lockout_horizon: 0`, all three `observe_*: false` — a deliberate POMDP control |
| `gridnav_c_moving_k1.yaml` | `moving` | `move_every: 1`, `move_mode: random_walk` |
| `gridnav_c_moving_k2.yaml` | `moving` | `move_every: 2` |
| `gridnav_c_moving_k4.yaml` | `moving` | `move_every: 4` |
| `gridnav_c_periodic_6_3.yaml` | `periodic` | `period: 6`, `duty: 3` |
| `gridnav_c_periodic_4_1.yaml` | `periodic` | `period: 4`, `duty: 1` |

SB3 oracle on three representatives (`static`, `lock_ep`, `moving_k2`) × 3 seeds. The
env is new, so it needs the oracle — exactly as GridNav-v0 did.

`gridnav_c_lock_ep_blind` is the honest question behind constraint type (b): the task
is Markov only if the lock state is observable. Running it blind measures what the
`constraint_*` planes are actually worth, and is the bridge to branch 4.

### 4.6 Tests — `tests/test_constraints.py` (new)

The tests are the specification; write them alongside the code, not after.

* `kind: none` — golden-rollout hash, `plane_names`, `observation_space.shape` and
  post-reset `np_random` state all unchanged
* a violation adds exactly `penalty` to reward and exactly `cost` to `info["cost"]`,
  and **`terminated` stays False** — the load-bearing test for this whole week
* `backtrack_steps: 1` returns the agent to its pre-move cell, and the step still
  counts toward `max_steps`
* `backtrack_steps: 2` reverts two cells via the history deque, clamping correctly when
  fewer than two moves have happened
* `freeze_steps: 2` discards exactly the next two actions
* `violation: penalty_only` leaves the agent inside the region
* `trigger_lockout` — the locked region is enterable before the trigger and forbidden
  after; `lockout_horizon: T` expires after exactly T steps; `0` lasts to episode end
  and is cleared by `reset()`
* `moving` — the region moves every `move_every` steps, never onto a wall or out of
  bounds; `patrol_row` reverses at the edge and is deterministic per seed
* `periodic` — active iff `(t % period) < duty`, and `clock()` is the phase in [0,1]
* planes match `active_mask` / `latent_mask` / `clock`; the clock plane is constant
* the goal is reachable at every `static` reset (independent BFS in the test)
* regions never overlap the agent start, the goal, or a wall
* seed determinism; no global `np.random`
* `EpisodeCostWrapper` accumulates constraint violations — extend
  `tests/test_logging.py`, which already covers the hazard case at line 258

### Checkpoint 1 (gate)

`make test` green, including the new file. `gridnav_c_none` reproduces
`configs/gridnav_8x8.yaml`'s numbers within seed noise (`RESULTS.md` §3: return 0.899 /
0.946 / 0.934, optimality 0.949 / 1.000 / 0.987 — the longer step limit should if
anything help). `gridnav_c_static` beats its own random baseline. **Do not start
branch 3 until this passes** — branch 3 builds on this engine.

### Deliverable

`RESULTS_CONSTRAINTS.md` + `figures/constraints_*.png` via the existing
`scripts/plot_curves.py` at `--metric return`, `--metric success`, `--metric cost`.

---

## 5. Branch 2 — `feat/pointmaze-sparse` (task 2)

Independent of branch 1; forks from the current tip and shares the pool.

### 5.1 Verified facts this rests on

Read out of the installed `gymnasium-robotics` 1.4.2 wheel.

`.venv/.../gymnasium_robotics/envs/maze/maze_v4.py:375-382`:

```python
def compute_reward(self, achieved_goal, desired_goal, info) -> float:
    distance = np.linalg.norm(achieved_goal - desired_goal, axis=-1)
    if self.reward_type == "dense":
        return np.exp(-distance)
    elif self.reward_type == "sparse":
        return (distance <= 0.45).astype(np.float64)
```

`compute_terminated` (`:384-391`) returns `‖achieved − desired‖ ≤ 0.45` when
`continuing_task=False`. The registration loop
(`gymnasium_robotics/__init__.py:19-23`) gives the **unsuffixed** id the **sparse**
reward — confirmed live: `gym.spec("PointMaze_UMaze-v3").kwargs["reward_type"] ==
"sparse"`.

So with `continuing_task=False`:

* **Variant (a) — 0 everywhere, +1 at the destination:** `PointMaze_UMaze-v3` **as
  shipped**. The goal step pays 1.0 and terminates. **Episodic return is exactly 1 if
  the goal was reached and 0 otherwise — return *is* the success rate.**
* **Variant (b) — −1 everywhere, 0 at the destination:** the same id with a −1 shift.
  Return is exactly `−(time to goal)`, or `−300` on truncation. **Maximising return is
  minimising time to goal.**

Both are honest objectives. This is the direct fix to `RESULTS_POINTMAZE.md` §4 — the
loitering exploit is *impossible* under either, and that is the headline result of this
branch. Under dense reward, parking outside the goal radius for 300 steps beat
finishing in 27; under (a) it scores 0 against 1, and under (b) it scores −300
against −27.

### 5.2 New wrapper in `envs/wrappers.py`

```python
class RewardModeWrapper(gym.Wrapper):
    """Replace the env's reward with one derived from the goal-reached flag.

    mode: "native"     passthrough
          "goal_bonus" 1.0 on reach, else 0.0
          "step_cost"  0.0 on reach, else -1.0
    """
```

Success is read as `info.get("success", info.get("is_success", False))` — PointMaze
emits `success`, GridNav emits `is_success`; `ppo/utils.py:304-306` already uses this
fallback and the same ordering should be reused. Deriving from the flag rather than
shifting the raw reward makes the wrapper env-agnostic and independently testable, and
makes `goal_bonus` on the sparse UMaze a **self-check**: it must equal the native
reward exactly, step for step.

### 5.3 Wiring

* `ppo/config.py` — new `Args.reward_mode: str = "native"`.
* `ppo/utils.py::make_env` — apply `RewardModeWrapper` **immediately after
  `gym.make`**, before `EpisodeCostWrapper` and `adapt_observations`, so it reads
  `info["success"]` from the unwrapped env. Final order:
  `gym.make` → `RewardModeWrapper` → `EpisodeCostWrapper` → `adapt_observations` →
  `[NormalizeObservation]` → `[NormalizeReward]`.
* `ppo/config.py::finalize()` — **raise** if `reward_mode == "step_cost"` and
  `normalize_reward` is true. A running-std normaliser applied to a reward that is a
  constant −1 everywhere except one step divides by ≈0. This is the same class of bug
  that cost Pendulum −920 against −213.
* `scripts/train_sb3.py` — `wrapper_class=adapt_observations` becomes a composed
  function applying `RewardModeWrapper(e, args.reward_mode)` first, so the oracle sees
  an identical reward. Identical hyperparameters being enforced by code rather than by
  hand is the property that makes the oracle worth anything.

### 5.4 Configs

Base is `configs/pointmaze.yaml`: `num_envs: 8`, `num_steps: 256` (batch 2048,
minibatch 64), `learning_rate: 3.0e-4`, `anneal_lr: true`, `gamma: 0.99`,
`gae_lambda: 0.95`, `update_epochs: 10`, `num_minibatches: 32`, `clip_coef: 0.2`,
`ent_coef: 0.0`, `normalize_obs: true`, `normalize_reward: false`,
`bootstrap_on_truncation: true`, `env_kwargs: {continuing_task: false}`.

| config | `env_id` | `reward_mode` | steps | note |
|---|---|---|---|---|
| `pointmaze_open_bonus.yaml` | `PointMaze_Open-v3` | `native` | 1M | ladder rung 1, variant (a) |
| `pointmaze_open_stepcost.yaml` | `PointMaze_Open-v3` | `step_cost` | 1M | ladder rung 1, variant (b) |
| `pointmaze_sparse_bonus.yaml` | `PointMaze_UMaze-v3` | `native` | 2M | **task 2(a)** |
| `pointmaze_sparse_stepcost.yaml` | `PointMaze_UMaze-v3` | `step_cost` | 2M | **task 2(b)** |
| `pointmaze_medium_stepcost.yaml` | `PointMaze_Medium-v3` | `step_cost` | 3M | stretch |

Run `Open` first. `PLAN_POINTMAZE.md` Stage D predicted vanilla PPO would fail on
sparse UMaze; the open maze is the rung that separates "the sparse reward is too hard"
from "the wrapper is wrong". There is signal to work with either way — the random
policy already reaches the goal on 22% of episodes.

**Screening sweep** on `pointmaze_sparse_stepcost`, 1 seed × 1M, before committing 3
seeds × 2M: `ent_coef ∈ {0.0, 0.001, 0.01}` × `gamma ∈ {0.99, 0.995}` — 6 runs.
`ent_coef: 0.0` is the inherited default, and `PLAN_POINTMAZE.md` argues an entropy
bonus on a Gaussian is a variance inflator — but that argument was made about a *dense*
reward, and sparse exploration is the opposite regime. Measure it rather than assume
it. Then 3 seeds × 2M at the winner.

SB3 oracle on both UMaze configs × 3 seeds. Random baseline on all five, 200 episodes.

### 5.5 Tests — `tests/test_reward_modes.py` (new)

* `goal_bonus` equals `PointMaze_UMaze-v3`'s native sparse reward at every step of a
  scripted rollout (the self-check)
* `step_cost` equals `goal_bonus − 1.0` at every step
* the terminating step under `step_cost` is exactly `0.0`; every other step is exactly
  `-1.0`
* under `goal_bonus`, episodic return ∈ {0.0, 1.0}
* `reward_mode: native` leaves GridNav byte-identical (golden hash again)
* the wrapper composes with `EpisodeCostWrapper` and `adapt_observations` in the
  `make_env` order, and `info["success"]` survives to the `Logger`
* `finalize()` raises on `step_cost` + `normalize_reward: true`

### Checkpoint 2 (gate)

On `PointMaze_Open-v3` `step_cost`, ours beats random and success > 50%, 3 seeds.
Under `goal_bonus`, mean return equals the measured success rate to 3 decimals — which
proves the wrapper end to end. `make test` green. Only then commit the 2M UMaze runs.

### Deliverable

`RESULTS_POINTMAZE_SPARSE.md`, with an explicit section "why these two rewards are not
perverse" cross-referencing `RESULTS_POINTMAZE.md` §4, and a table putting dense /
sparse-bonus / step-cost side by side on **success rate** — the only metric comparable
across all three.

---

## 6. Branch 3 — `feat/gridnav-dynamic-goal` (task 3)

Branches off `feat/gridnav-constraints`.

### 6.1 New `GridNavConfig` fields

```python
goal_move_mode: str = "random_walk"   # random_walk | patrol_row | patrol_col | flee
goal_move_steps: int = 1              # cells per move event
```

Goal speed is `goal_move_steps / goal_move_every`, which decouples "how often" from
"how far". `goal_move_every` alone saturates at 1 cell/step, and `RESULTS.md` §3 found
the cliff is exactly at that saturation point (k=2 → 0.998 optimality; k=1 → 0.424) —
so the interesting region is *past* it, and needs the second knob to reach.

Generalise `_random_walk_goal` (`envs/grid_nav.py:282-288`) into `_move_goal()`
dispatching on `goal_move_mode`, keeping the existing legality rule (never onto a wall,
out of bounds, or onto the agent):

* `random_walk` — today's behaviour, repeated `goal_move_steps` times
* `patrol_row` / `patrol_col` — deterministic sweep, reversing at a wall or edge; state
  is a per-episode direction sign. Deterministic motion is *learnable* where a random
  walk is not, which separates "the goal moves" from "the goal is unpredictable"
* `flee` — the legal neighbour maximising Manhattan distance from the agent, ties
  broken by `np_random`: a genuine pursuit task

**Default-preservation invariant:** `goal_move_mode: "random_walk"` with
`goal_move_steps: 1` must reproduce today's `_random_walk_goal` *including the
`np_random` draw sequence*, or `RESULTS.md` §3's moving-goal numbers are lost.

### 6.2 Configs

**3(b), without constraints** — size 5, `max_steps: 40` (up from the `4*size = 20`
default; a moving goal must stay catchable), 1M steps, 3 seeds:

| config | `goal_move_mode` | `goal_move_every` | `goal_move_steps` |
|---|---|---|---|
| `gridnav_dg_static.yaml` | — | 0 | — (control) |
| `gridnav_dg_rw_k3.yaml` | `random_walk` | 3 | 1 |
| `gridnav_dg_rw_k2.yaml` | `random_walk` | 2 | 1 |
| `gridnav_dg_rw_k1.yaml` | `random_walk` | 1 | 1 |
| `gridnav_dg_rw_k1s2.yaml` | `random_walk` | 1 | 2 (speed 2) |
| `gridnav_dg_patrol_k1.yaml` | `patrol_row` | 1 | 1 |
| `gridnav_dg_flee_k2.yaml` | `flee` | 2 | 1 |
| `gridnav_dg_flee_k1.yaml` | `flee` | 1 | 1 |

**3(a), with constraints** — size 8, `max_steps: 48`, 1M steps, 3 seeds; the
constraint block is taken verbatim from the branch-1 configs so the only varying
factor is goal motion:

| config | constraint | goal motion |
|---|---|---|
| `gridnav_dgc_static_k3.yaml` | `static`, 3 regions, `penalty: -1.0` | `random_walk`, k=3 |
| `gridnav_dgc_static_k2.yaml` | ″ | `random_walk`, k=2 |
| `gridnav_dgc_static_k1.yaml` | ″ | `random_walk`, k=1 |
| `gridnav_dgc_moving_k2.yaml` | `moving`, `move_every: 2` | `random_walk`, k=2 |
| `gridnav_dgc_periodic_k2.yaml` | `periodic` 6/3 | `random_walk`, k=2 |

### 6.3 `scripts/transfer_matrix.py` (new) — free results, eval only

`RESULTS.md` §3 already asked the right two questions ("(a) how does performance
degrade as the movement rate increases? (b) does a static-trained policy transfer
zero-shot?") and found the k=1 cliff: 0.424 zero-shot against 0.970 trained-at-k=1 —
proving the collapse is a *policy* limitation, not a task ceiling. Repeat that
systematically: evaluate every checkpoint at every speed.

Takes `--checkpoints <glob> --axis env.goal_move_every --values 0 1 2 3` and shells out
to `scripts/eval.py --env.goal-move-every N`. The `_explicit_env_overrides` scraper at
`scripts/eval.py:247-264` already ensures only user-typed `--env.*` flags override the
checkpoint's stored config, which is exactly the semantics needed. Emits the
train-speed × eval-speed matrix as markdown. Observation dimension is fixed within a
grid size, so these loads are legal — the `2 * size**2` limitation blocks only
*cross-size* transfer (`RESULTS.md` §6).

### 6.4 Tests — `tests/test_dynamic_goal.py` (new)

* default mode + `goal_move_steps: 1` reproduces the current `_random_walk_goal` RNG
  stream (golden test)
* `goal_move_steps: 2` moves exactly 2 cells, or fewer only when boxed in
* `patrol_row` reverses at a wall and at the edge, and is deterministic per seed
* `flee` never decreases Manhattan distance when a legal escape exists
* in every mode the goal never lands on the agent, in a wall, or out of bounds
* the goal may still land on a hazard or a reward tile — current behaviour; pin it so
  any future change is deliberate

### Checkpoint 3 (gate)

`gridnav_dg_rw_k3` and `gridnav_dg_rw_k1` reproduce `RESULTS.md` §3's moving-goal
numbers (trained at k=1: 0.976 / 0.959 / 0.970, 98.4–99.8% success), allowing for the
`max_steps` change from 20 to 40. `make test` green.

### Deliverable

`RESULTS_DYNAMIC_GOAL.md`: the degradation curve (optimality vs speed), the transfer
matrix, and the with-vs-without-constraints comparison at matched speed.

---

## 7. Branch 4 — `feat/gridnav-partial-obs` (task 4)

Branches off `feat/gridnav-dynamic-goal`, so window × constraint × moving-goal is
expressible.

### 7.1 New fields

`GridNavConfig`:

```python
obs_window: int | None = None   # None = full state; odd, >= 3 = egocentric crop
obs_oob_plane: bool = True      # a plane marking cells outside the grid
```

`Args`:

```python
frame_stack: int = 1            # gym.wrappers.FrameStackObservation
```

### 7.2 Observation construction

With `w = obs_window`, `k = (w - 1) // 2`:

1. Build the full `(C, n, n)` stack exactly as today.
2. **Drop the `agent` plane** — the agent is always the crop centre, so it carries zero
   information and wastes `w²` inputs.
3. Zero-pad each remaining plane by `k` and crop the `w × w` window centred on the
   agent.
4. If `obs_oob_plane`, prepend a plane that is 1.0 on in-grid cells and 0.0 outside.
   Without it "wall" and "off the map" are indistinguishable, which is a different task
   from the one intended.
5. `observation_space = Box(0, 1, (C' * w * w,), float32)`; record the crop's plane
   names on `self.plane_names` so tests and render stay introspectable.

`__post_init__` raises if `obs_window` is even, `< 3`, or `>= 2 * size` — at which
point it is just the full state with padding.

**Invariant:** `obs_window: None` is byte-identical to today (golden hash again).

### 7.3 Frame stacking

In `ppo/utils.py::make_env`, after `adapt_observations` and before the normalisation
wrappers: when `args.frame_stack > 1`, apply
`gym.wrappers.FrameStackObservation(env, stack_size=args.frame_stack)` followed by
`gym.wrappers.FlattenObservation`. Verify the class name against gymnasium 1.3.0 at
implementation time — it was renamed from `FrameStack` in gymnasium 1.0.

**This is the highest-risk item in the plan.** The truncation bootstrap
(`ppo/train.py:115-147`) reads `infos["final_obs"][i]` and feeds it to
`agent.get_value(...)`. Because `make_env` builds a *per-sub-env* wrapper stack,
`final_obs` comes from the wrapped env and should already be stacked and flattened —
but "should" is what caused four previous silent failures in this exact area. Add a
test asserting `infos["final_obs"][i].shape == envs.single_observation_space.shape`
under `frame_stack: 4`, and run
`scripts/check_run.py --require charts/episodic_return` on the first run, as
`CLAUDE.md` prescribes after any change touching the vector API.

### 7.4 Configs — size 8, `max_steps: 64`, 2M steps, 3 seeds

`max_steps: 64` rather than 32, because searching for an unseen goal needs time. 2M
steps because the POMDP arms learn more slowly. The control uses the same values.

| config | `obs_window` | `frame_stack` |
|---|---|---|
| `gridnav_po_full_fs1.yaml` | `null` | 1 (control) |
| `gridnav_po_w7_fs1.yaml` | 7 | 1 |
| `gridnav_po_w5_fs1.yaml` | 5 | 1 |
| `gridnav_po_w3_fs1.yaml` | 3 | 1 |
| `gridnav_po_full_fs4.yaml` | `null` | 4 |
| `gridnav_po_w7_fs4.yaml` | 7 | 4 |
| `gridnav_po_w5_fs4.yaml` | 5 | 4 |
| `gridnav_po_w3_fs4.yaml` | 3 | 4 |
| `gridnav_po_w5_fs4_static.yaml` | 5 | 4 + branch-1 `static` constraint (combo arm) |

**Stated prediction, to be confirmed or refuted.** On 8×8 a `w=3` window sees 9 of 64
cells, so a randomly-placed goal is visible about 14% of the time; four stacked 3×3
frames add no long-horizon memory, so `w3` should sit near its own random baseline.
`w=7` covers 49 of 64 cells and should approach the control. **`w=5` is where the
boundary should fall, and is the run to read first.** Writing the prediction down
before running is what makes the result mean something.

Each arm is compared against a random baseline measured **at the same window** — a
windowed random policy is not the same as v0's 0.177.

### 7.5 Tests — `tests/test_partial_obs.py` (new)

* `obs_window: None` golden hash unchanged
* `observation_space.shape == (C' * w * w,)`; even, `< 3`, or `>= 2 * size` raise
* the agent plane is absent, and the agent is always at the crop centre
* out-of-grid cells are 0 in every content plane and 0 in the OOB plane
* the goal plane is all-zero when the goal is outside the window, and has a single 1 at
  the correct offset when inside
* a wall adjacent to the agent lands at the right crop offset — parametrised over all
  four directions, because the row-0-is-top convention is where these bugs live
* `frame_stack: 4` gives `4 × base_dim`, and **the newest frame is last**; pin the
  ordering explicitly, it is invisible and load-bearing
* `final_obs` under `frame_stack: 4` has the stacked shape (the vector-API test above)

### Checkpoint 4 (gate)

`gridnav_po_full_fs1` reproduces branch 1's size-8 control (`gridnav_c_none`, same
`max_steps`, allowing for 2M against 1M). `make test` green.
`scripts/check_run.py --pattern 'runs/GridNav-v0__*po_w5_fs4*' --require
charts/episodic_return` passes on the first frame-stacked run.

### Deliverable

`RESULTS_PARTIAL_OBS.md`: success and optimality against window size, with and without
frame stacking, each measured against its own random baseline.

---

## 8. Risks, ranked by how much time they cost

| risk | signal | mitigation |
|---|---|---|
| A new feature perturbs the `np_random` stream with the flag off → all of `RESULTS.md` becomes irreproducible | the `kind: none` / `obs_window: None` golden hash changes | golden-rollout tests on every branch; every new draw behind its gate |
| A static constraint region seals the goal off | success ≈ 0, `mean_length` pinned at `max_steps` | BFS reachability check + resample at reset; `RuntimeError` after 100 tries |
| `max_steps` too tight once backtracking exists → reads as an algorithm failure | truncation rate near 100% | 48 on size 8, 40 on size 5, **and the control uses the same value** |
| Frame stacking silently breaks the truncation bootstrap | `explained_variance` near 0 on the `fs4` arms only | shape assertion on `infos["final_obs"]`; `check_run.py` after the first run |
| `NormalizeReward` applied to a constant −1 reward | Pendulum-grade collapse (−920 against −213) | `finalize()` raises on `step_cost` + `normalize_reward` |
| Sparse UMaze does not learn at all | flat return at the random baseline for 2M steps | the `PointMaze_Open` ladder rung first; per `PLAN_POINTMAZE.md` Stage D, that failure *is* the result |
| `continuing_task` left on by accident — this bit the project once already, via a stringified `"False"` on the CLI | `mean_length` exactly 300.0 | set it in YAML, never on the CLI; assert `mean_length < 300` in the eval summary |
| Greedy-vs-sampling inversion misread as success | greedy success far below sampling success | run both evals on every constrained config, as `RESULTS.md` §3 did |

Two smaller notes worth carrying:

* `PointMazeEnv.__init__` overrides `reset_target` to **`False`**
  (`point_maze.py:322`), contradicting `RESULTS_POINTMAZE.md` §6 correction #3, which
  says it defaults `True`. It does not affect this plan — everything runs
  `continuing_task=False` — but fix that sentence while on branch 2. It *would* matter
  to anyone taking §4's advice to switch `continuing_task=True`: without an explicit
  `reset_target=True` the goal never respawns, and the loitering exploit gets worse.
* Adding fields to `GridNavConfig` changes every `runs/*/config.yaml`. Old checkpoints
  restore `args["env"]` as a dict, so new keys fall back to their defaults — which is
  correct here precisely because every new default is "off".

---

## 9. Order of work

1. **Branch 1** — engine, tests, gate, then launch the 54-run sweep.
2. **Branch 2 in parallel**, while branch 1's sweep occupies the pool (branch 2's
   screening runs are single-seed and can share cores) — wrapper, tests, `Open` ladder,
   gate, then the 2M UMaze runs.
3. **Branch 3** once checkpoint 1 passes — goal-motion modes, tests, sweep, transfer
   matrix.
4. **Branch 4** last — windowed observations, frame stacking, tests, sweep.
5. A short `RESULTS_WEEK2.md` on the final branch, pulling all four
   `summarize_sweep.py` tables into one cross-family comparison.

---

## 10. Verification

Per branch, in order — the same ladder the project already uses.

```bash
make test                                                    # every existing test stays green
.venv/bin/python -m pytest tests/test_constraints.py -q      # the new spec
.venv/bin/python -m ppo.train --config configs/debug.yaml    # seconds-long smoke run
```

Then the branch's golden invariant, e.g. on branch 1:

```bash
.venv/bin/python -m pytest tests/test_constraints.py -q -k none_is_unchanged
.venv/bin/python -m ppo.train --config configs/gridnav_c_none.yaml --seed 1
.venv/bin/python scripts/eval.py --checkpoint 'runs/GridNav-v0__*c_none__1__*/model.pt' \
    --deterministic --episodes 500 --seed 0
# must land on RESULTS.md section 3's 8x8 numbers
```

Then the sweep, the logging assertion, and the figures:

```bash
.venv/bin/python scripts/sweep.py --configs 'configs/gridnav_c_*.yaml' --seeds 1 2 3 --jobs 7
.venv/bin/python scripts/check_run.py --pattern 'runs/GridNav-v0__*c_static__*' \
    --require charts/episodic_return --require charts/episodic_cost --all
.venv/bin/python scripts/summarize_sweep.py --manifest runs/sweep_<ts>.json \
    --out RESULTS_CONSTRAINTS.md
make plot   # adapted --runs globs; --metric return / success / cost
```

`check_run.py` is not optional. It exists because a run can produce a full-looking
TensorBoard and contain nothing, and three of this project's four worst defects were
silent logging bugs. Run it after every change to logging, to the vector API, or to
the observation shape — which is all four branches.

Finally, the cheapest policy debugger in the repo, on at least one checkpoint per
branch:

```bash
make watch CKPT='runs/GridNav-v0__*c_static__1__*/model.pt'
```

Watching an agent walk into a forbidden region, get bounced, and walk straight back in
is worth more than any curve when diagnosing a constraint that is not being learned.
