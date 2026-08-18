# Plan — solving PointMaze with this PPO

The natural next environment: same task *shape* as GridNav (navigate to a goal, walls in the
way, a step limit), but continuous actions, continuous state, physics, and a much longer
horizon. It is `RESULTS_EXPLAINED.md` VII.8 and VII.9 collapsed into one target, and it is
the first environment in this project that is **not ours**, which is what makes a result on
it worth quoting.

Everything in the "Facts" section below was read out of the `gymnasium-robotics` 1.4.2 wheel
on 2026-08-11, not recalled. Nothing has been installed — the venv is untouched.

---

## 0. The strategy, unchanged

The rule that made GridNav work applies verbatim: **never debug a new algorithm and a new
environment at the same time.** Continuous actions are new algorithm; PointMaze is a new
environment. So they get verified separately, in this order:

| stage | what is new | oracle / gate | why this order |
|---|---|---|---|
| **A** | continuous-action PPO | `Pendulum-v1`, known-good target ≈ −200 | Pendulum has no walls, no sparsity, no physics surprises. If the Gaussian policy is wrong, it fails here, where nothing else can be blamed. |
| **B** | PointMaze itself | SB3 PPO on `PointMaze_UMazeDense-v3` | Establishes the environment is learnable *on this machine* before our code sees it. Exactly the role SB3 played for GridNav. |
| **C** | both together | ours vs SB3, 3 seeds | The comparison figure. |
| **D** | the actual research question | sparse reward, bigger mazes | Only meaningful once A–C are green. |

Skipping A is the single most likely way to lose a week here.

---

## 1. Facts about PointMaze (verified, `gymnasium-robotics` 1.4.2)

**Environment ids.** Registration loops over `reward_type in ["sparse", "dense"]` with
`suffix = "Dense" if reward_type == "dense" else ""`. So the *unsuffixed* id is the **sparse**
one — the opposite of what the class default (`reward_type="dense"`) suggests:

| id | reward | `max_episode_steps` |
|---|---|---|
| `PointMaze_UMaze-v3` | sparse | 300 |
| `PointMaze_UMazeDense-v3` | dense | 300 |
| `PointMaze_Open[Dense]-v3` | — | 300 |
| `PointMaze_Medium[Dense]-v3` | — | 600 |
| `PointMaze_Large[Dense]-v3` | — | 800 |

Also `_Diverse_G` (many goal cells) and `_Diverse_GR` (many goal *and* reset cells) variants.

**Action space.** `Box(-1, 1, (2,), float64)` — linear force in x and y. Clipped internally.
Control frequency 10 Hz, `frame_skip=1`.

**Observation space.** `Dict` with three float64 Boxes:
`observation` (4,) = `[x, y, vx, vy]`, `achieved_goal` (2,), `desired_goal` (2,).
`gym.wrappers.FlattenObservation` concatenates Dict keys in sorted order, so the flat vector
is **8-dimensional**: `[achieved_goal(2), desired_goal(2), observation(4)]`. `achieved_goal`
duplicates `observation[:2]`, so two of the eight numbers are redundant — harmless.

**Reward.** With `d = ‖achieved_goal − desired_goal‖`:
* dense: `exp(−d)` every step, so per-step reward ∈ (0, 1] and a 300-step episode returns up
  to ~300. **Never negative and never zero** — there is no step penalty, so "do nothing"
  still accrues reward. This changes what a good return looks like relative to GridNav.
* sparse: `1.0` if `d ≤ 0.45` else `0.0`. Return = number of steps spent inside the goal
  radius.

**Termination, and the trap.** `continuing_task=True` is the default, and under it
`compute_terminated` **always returns `False`**. The goal instead *respawns* somewhere else
when reached (`update_goal`, requires `reset_target=True` and more than one goal cell).
`compute_truncated` also always returns `False` — truncation comes from the `TimeLimit`
wrapper that registration installs via `max_episode_steps`.

Consequences, both of which matter to us:
1. **Every episode ends in truncation, never termination.** Our truncation bootstrapping
   (`bootstrap_on_truncation=True`) is not a nicety here, it is the whole value function.
   cleanrl's behaviour (treat truncation as termination) would zero the bootstrap on 100% of
   episode ends and teach the critic that the world ends every 300 steps. This is the
   sharpest possible demonstration of the divergence documented in `reference/README.md`.
2. `is_success` does not exist in PointMaze's info dict; success has to be derived from
   `d ≤ 0.45`, and under `continuing_task` the honest metric is "goals reached per episode",
   not "did it succeed".

**Recommendation:** pass `continuing_task=False` for stages B and C. That makes the task
episodic and goal-reaching — directly comparable to GridNav, and it makes `terminated` and
`truncated` genuinely different events again, which is what the buffer's hardest code path
is for. Keep `continuing_task=True` as a later variant.

**Dependencies.** `gymnasium-robotics>=1.4.2` requires `mujoco>=2.2`, `gymnasium>=1.2`
(we have 1.3.0 — compatible), plus PettingZoo, Jinja2, imageio, packaging. MuJoCo is a pure
CPU physics engine with prebuilt wheels; **no CUDA and no system packages are required**,
which is what makes this viable on a locked-down shared box.

---

## 2. What has to change in our code

Six changes. Five are small; one is the real work.

### 2.1 `ppo/core.py` — a Gaussian policy head (the real work, ~25 lines)

Currently `ActorCritic` hardcodes `Categorical(logits=...)`. Add a continuous branch:

* actor head emits `n_actions` **means**, initialised as now with `std=0.01`;
* a new `self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))` — state-independent log
  standard deviation, one per action dimension, shared across states (this is what cleanrl's
  `ppo_continuous_action.py` does; SB3 does the same by default);
* `Normal(mean, logstd.exp())`, with `log_prob(action).sum(1)` and `entropy().sum(1)`,
  because the dimensions are independent;
* `act(deterministic=True)` returns the **mean**, not an argmax.

Keep the discrete path intact and switch on the action space — a `Discrete`/`Box` flag passed
in from `train.py`. Do not fork the file: the GridNav results must remain reproducible from
the same code, and `tests/test_core.py` must keep passing unchanged.

Two details that are silent killers:
* **`logstd` as a `Parameter`, not an output head.** A state-dependent std is a
  well-known way to get instant entropy collapse on sparse tasks.
* **Do not clip the action before storing it.** Store what the policy sampled; let the env
  clip. Storing the clipped action makes `log_prob` inconsistent with the stored action and
  the ratio meaningless — the continuous analogue of "resampling in the update".

### 2.2 `ppo/buffer.py` — action dtype

`RolloutBuffer.__init__` allocates `self.actions` with `dtype=torch.long`. That silently
truncates a continuous action to zero. Make the dtype a constructor argument (`torch.long`
for `Discrete`, `torch.float32` for `Box`). Nothing else in the buffer is
action-type-dependent; `compute_gae` is untouched.

### 2.3 `ppo/train.py` — three lines

* `n_actions = int(envs.single_action_space.n)` → `.shape[0]` for `Box`.
* `mb["actions"].long()` in the update → no cast for continuous.
* pass the action-space kind through to `ActorCritic` and `RolloutBuffer`.

### 2.4 `ppo/utils.py` — drop the discrete-only assertion

`make_vector_env` asserts `isinstance(envs.single_action_space, gym.spaces.Discrete)`.
Replace with an assertion that it is `Discrete` **or** a 1-D `Box`, so an unsupported space
(e.g. `MultiDiscrete`) still fails loudly rather than producing garbage.

### 2.5 Observation normalisation — new, and probably mandatory

GridNav observations are one-hot in [0, 1]; PointMaze's are unbounded physical quantities
(positions ~±4, velocities ~±5, and `Box(-inf, inf)` in principle). Every continuous-control
PPO baseline — cleanrl's `ppo_continuous_action.py`, SB3's `VecNormalize`, the 37-details
post (details #14–15) — normalises observations with a running mean/std, and usually clips
reward too. Use `gym.wrappers.NormalizeObservation` +
`gym.wrappers.TransformObservation(clip to ±10)`, applied per sub-env inside `make_env`.

Two consequences to design around now rather than discover later:
* the normaliser is **stateful**, so its running statistics must be saved next to `model.pt`
  and restored in `eval.py`/`record.py`, or evaluation silently scores a different function
  than training produced. Add it to `save_checkpoint`.
* it must be **off** for GridNav, or every existing number in `RESULTS.md` becomes
  irreproducible. Gate it behind a config flag (`normalize_obs: bool = False`).

Reward normalisation (`NormalizeReward`) is a separate flag; try without it first, since
dense PointMaze rewards are already bounded in (0, 1].

### 2.6 Adapters and eval

`envs/adapters.py` already handles `Dict` → flat `float32` (that is exactly the MiniGrid case
it was written for), so **no change** — this is the payoff for `train.py` never importing
`envs`. `scripts/eval.py` needs the success criterion `d ≤ 0.45` computed from the
observation instead of `info["is_success"]`, and `scripts/record.py` needs `MUJOCO_GL` set
(below).

---

## 3. Environment setup (project-local, no sudo)

```bash
source scripts/env.sh
uv pip install --python .venv/bin/python "gymnasium-robotics>=1.4.2"   # pulls mujoco
```

Add to `pyproject.toml` under a new `[project.optional-dependencies] robotics` extra rather
than the base dependency list, so a plain `make setup` stays lightweight.

**Headless rendering.** MuJoCo defaults to a GLFW window, which does not exist over SSH.
Before any `render_mode="rgb_array"` call:

```bash
export MUJOCO_GL=egl      # or osmesa if EGL is unavailable on this box
```

Training itself renders nothing and does not need this. Verify with a one-liner before
trusting `scripts/record.py`. If neither backend works, the fallback is to plot trajectories
from `episodes.csv` with matplotlib — a 2-D maze plots perfectly well without a renderer.

**Smoke test before writing any PPO code:**

```python
import gymnasium as gym, gymnasium_robotics                     # noqa: F401
env = gym.make("PointMaze_UMazeDense-v3", continuing_task=False)
print(env.observation_space, env.action_space, env.spec.max_episode_steps)
```

---

## 4. Staged plan with gates

### Stage A — continuous PPO on Pendulum-v1  (½ day)

`Pendulum-v1` is built into gymnasium: no new dependency, `Box(-2,2,(1,))` actions,
`Box(3,)` observations, 200-step episodes, dense reward. cleanrl's documented result is
≈ −200 at 1M steps (`ppo_continuous_action.py` defaults: `learning_rate=3e-4`,
`num_envs=1`, `num_steps=2048`, `num_minibatches=32`, `update_epochs=10`, `gamma=0.9`).

* Write `configs/pendulum.yaml`, `tests/test_core_continuous.py` (shapes, `.sum(1)`
  reduction, deterministic path returns the mean, `logstd` is a leaf parameter that receives
  gradient), then the 2.1–2.4 code changes.
* **Extend the mutation-testing discipline**: a test must fail if `log_prob` is not summed
  over dimensions, and another if the stored action is the clipped one.

> **Gate A:** ≥ −250 mean episodic return over the last 10% of 1M steps, 3 seeds, and
> `explained_variance` > 0.5. Also `make test` still green — the GridNav path must be
> untouched. **Do not proceed until this passes.**

### Stage B — SB3 oracle on PointMaze  (½ day, mostly waiting)

`scripts/train_sb3.py` needs `policy="MultiInputPolicy"` (or keep `MlpPolicy` and let our
`adapt_observations` flatten first — prefer this, it keeps the two agents on *identical*
inputs, which is the only way the comparison is fair).

Run `PointMaze_UMazeDense-v3`, `continuing_task=False`, 1M steps, 3 seeds. Also run the
random-policy baseline (`make baseline` equivalent) — on a dense reward that is never
negative, the random baseline is far from zero and it is the number that makes "0.6 return"
interpretable.

> **Gate B:** SB3 clearly beats random and its success rate approaches 100%. If SB3 cannot
> solve UMaze, the configuration is wrong (most likely `continuing_task`, normalisation, or
> the step limit) — fix that before blaming our PPO. This is exactly what SB3 was for on
> GridNav and it is the reason that project never got stuck.

### Stage C — our PPO on PointMaze  (1 day)

Same config, 3 seeds, plotted against SB3 and random with the existing `plot_curves.py`
(which now filters phantom episodes, so the figure is trustworthy by construction).

Starting hyperparameters — continuous PPO wants a *longer rollout and smaller LR* than our
GridNav settings, and the horizon is 300 steps rather than 20:

| param | GridNav | PointMaze (start here) | why |
|---|---|---|---|
| `learning_rate` | 2.5e-4 | 3e-4 | cleanrl continuous default |
| `num_envs` | 8 | 8 | keep; CPU-bound, MuJoCo steps are cheap |
| `num_steps` | 128 | 256 | batch 2048; a 300-step episode must fit meaningfully inside a rollout |
| `num_minibatches` | 4 | 32 | minibatch 64, per cleanrl continuous |
| `update_epochs` | 4 | 10 | ditto |
| `gamma` | 0.99 | 0.99 | horizon 300 → effective horizon 100 is fine |
| `gae_lambda` | 0.95 | 0.95 | unchanged |
| `ent_coef` | 0.01 | **0.0** | entropy bonus on a Gaussian is a variance *inflator*; cleanrl's continuous default is 0 |
| `total_timesteps` | 500k | 2M | 300-step episodes → 2M steps is only ~6.7k episodes |
| `normalize_obs` | false | **true** | §2.5 |

> **Gate C:** within noise of SB3 on `PointMaze_UMazeDense-v3`, 3 seeds. Anything else and
> the diff target is `~/projects/cleanrl/cleanrl/ppo_continuous_action.py` — vendor a patched
> copy into `reference/` the same way `ppo_cleanrl_ref.py` was vendored, with the gymnasium
> 1.3 patches and a provenance `.patch` file.

### Stage D — the questions worth answering  (open-ended)

Only once C is green:

1. **Dense → sparse.** `PointMaze_UMaze-v3` (sparse) is the real test: reward is 0 until the
   ball is within 0.45 of the goal, and random exploration in a U-shaped corridor rarely gets
   there. Expect vanilla PPO to fail. That failure is the *result*, and there are three
   principled responses, all already scaffolded by this project:
   * **potential-based shaping** — `envs/grid_nav.py` already implements Ng et al. 1999 with
     `Φ(terminal) = 0` enforced and a config assert that `shaping_gamma == gamma`. The same
     `Φ(s) = −‖pos − goal‖` applies here, as a wrapper rather than an env change, and the
     policy-invariance argument carries over unchanged.
   * **denser starts / curriculum** — begin near the goal, widen the reset distribution.
   * **HER**, which is why `achieved_goal`/`desired_goal` are in the observation at all —
     but HER is off-policy and does not compose with PPO; note it and move on.
2. **Maze scaling.** UMaze → Medium (600 steps) → Large (800). The interesting question is
   whether return degrades gracefully or falls off a cliff, which is the continuous analogue
   of the `goal_move_every` sweep in `RESULTS.md` §3.
3. **Size transfer, finally testable.** PointMaze's observation is 8-dimensional *regardless
   of maze size* — unlike GridNav's `2·size²`. So a UMaze-trained policy can be **loaded and
   evaluated on Medium and Large**, which is precisely the experiment `RESULTS_EXPLAINED.md`
   VI.1 says is architecturally impossible for GridNav. Expect it to fail (the policy has no
   map), but it will fail *informatively*, and it is a free result.
4. **Constrained RL.** Add hazard regions to the maze as a wrapper emitting `info["cost"]`,
   and the PPO-Lagrangian work (VII.2) transfers directly — the cost plumbing is now correct
   end to end (`EpisodeCostWrapper` is applied, `charts/episodic_cost` is logged).

---

## 5. Risks, ranked by how much time they can cost

| risk | signal | mitigation |
|---|---|---|
| Sparse UMaze is simply not solvable by vanilla PPO | flat return at exactly 0 for 2M steps | Expected. Budget for it: run dense first, treat sparse as Stage D, report the negative result with the shaping fix alongside. |
| `continuing_task=True` left on by accident | `terminated` never true; critic learns a 300-step doomsday | Assert it in the config, and add a test that PointMaze emits `terminated=True` at least once in N episodes. |
| Missing observation normalisation | entropy explodes, `approx_kl` ≫ 0.1, value loss huge | §2.5; check `approx_kl` in the first 50 updates, not at the end. |
| Normaliser state not saved | eval score ≪ training curve, reproducibly | Save it in the checkpoint (§2.5) and add a test that eval on the training env matches the last training window. |
| MuJoCo headless rendering | `record.py` crashes on GLFW | `MUJOCO_GL=egl`; matplotlib trajectory plots as fallback. Not on the critical path. |
| Wall-clock | 2M steps × MuJoCo physics ≫ GridNav | Measure SPS in Stage B before committing to 2M. See the GPU note — the answer is more CPU envs, not a GPU. |

## 6. Rough cost

| stage | effort | compute |
|---|---|---|
| A — continuous PPO + tests | ½–1 day | 3 × 1M Pendulum, minutes each |
| B — SB3 oracle | ½ day | 3 × 1M, dominated by MuJoCo stepping |
| C — ours + figure | 1 day | 3 × 2M |
| D — sparse / scaling / transfer | open-ended | many runs |

Stages A–C are a realistic three days, and they are what turns "PPO works on my own
gridworld" into "PPO works on a Farama benchmark with continuous actions".
