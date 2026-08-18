> **AMENDED after setup (Sun 9 Aug).** The original plan is intact below; every
> correction is marked **[CORRECTION]** inline. Four things turned out to be wrong,
> all traceable to one root cause: **this venv has gymnasium 1.3.0, but CleanRL pins
> 0.29.1**, and 1.0 made breaking changes to the vector API.
>
> 1. **Saturday's checkpoint never actually passed.** CleanRL's episode-logging block
>    does not fire on gymnasium 1.3, so that CartPole run logged *no*
>    `charts/episodic_return` at all — only losses, LR and SPS. It looked healthy and
>    contained nothing. Fixed: `reference/ppo_cleanrl_ref.py`.
> 2. **The CartPole gate below is unreachable** at ≤150k steps. Measured, not guessed —
>    see the Sunday checkpoint.
> 3. **`info["final_observation"]` does not exist** in gymnasium 1.3. It is
>    `infos["final_obs"]`, and only under `AutoresetMode.SAME_STEP`.
> 4. **CleanRL trains on a fake transition** every episode under gymnasium 1.x's new
>    default autoreset. On GridNav that is 5% of all data.
>
> Setup is done and committed: `envs/`, `reference/`, `configs/`, `tests/`, `scripts/`,
> plus `ppo/config.py` and `ppo/utils.py`. What remains for you is the algorithm —
> `ppo/core.py`, `ppo/buffer.py`, `ppo/train.py`, left as commented skeletons.
> See `README.md` for the operating manual and `reference/README.md` for the full
> gymnasium 1.3 story.

Tier 1 — read these

The 37 Implementation Details of PPO (Huang et al., ICLR Blog Track 2022). This is the single most valuable resource for someone implementing PPO the first time. It catalogs and documents PPO's salient implementation details with permanent links to the reference code, rather than introducing new improvements — orthogonal initialization, Adam epsilon, LR annealing, GAE, advantage normalization, value clipping, all of it. Every one of these is a thing that silently makes your agent not learn.
CleanRL ppo.py — a single ~350-line file, no abstraction, discrete actions, vectorized envs. This is your reference implementation. ppo_continuous_action.py is the continuous sibling. CleanRL's PPO implementations are augmented with the same code-level optimizations from openai/baselines, matched to the 37-details blog post. 
Cleanrl
Costa Huang's YouTube walkthrough — search "The 37 Implementation Details of PPO" on YouTube; he codes ppo.py line by line. ~1hr, worth it.
Spinning Up: PPO — cleanest pseudocode + the "why" behind the clip.

Tier 2 — papers, skim

PPO paper, arXiv:1707.06347 — short, readable, read §3 and Table 3 (hyperparameters).
GAE paper, arXiv:1506.02438 — you only need eq. 11–16.

Tier 3 — practical

SB3 PPO docs — your oracle baseline. Note SB3 includes modifications not in the original paper: normalized advantages and optional value-function clipping. 
Stable-Baselines3
rl-baselines3-zoo ppo.yml — tuned hyperparameters per environment. Steal from here.
Gymnasium: Create a Custom Environment — the tutorial builds exactly a GridWorld with agent/target positions, Dict observation space, and gym.register with max_episode_steps. This is literally your task. 
Gymnasium
Andrychowicz et al., What Matters in On-Policy RL (arXiv:2006.05990) — the large-scale ablation. Read the "recommendations" box only.
The core strategic decision

Never debug a new PPO implementation and a new environment at the same time. This is the thing that turns a 4-day project into a 3-week project. If nothing learns, you can't tell whether your GAE is wrong or your reward function is unlearnable.

So the plan is built around two independently-verified halves:

Verify the algorithm on CartPole-v1, where the correct answer is known (≈500 return) and CleanRL gives you a line-by-line diff target.
Verify the environment with SB3's PPO, which is known-correct, so any failure is your env's fault.

Only then combine.

Day-by-day plan (Sat 8th → Tue 11th night)
Saturday (today, remaining hours) — setup + concepts
pip install "gymnasium[box2d]" torch stable-baselines3 tensorboard numpy matplotlib

**[CORRECTION — done, differently.]** The venv already existed at `~/venvs/ppo-nav`
(symlinked as `.venv`). Deps are recorded in `pyproject.toml`; `make setup` reinstalls.
box2d was **skipped** — it needs swig to build, and LunarLander is only a stretch goal.
Use **Acrobot-v1** as the second sanity env instead: built in, zero deps, sparse-ish,
which is what the env table below wanted from Acrobot anyway.

Read Sobrino's article for the TRPO→PPO intuition (~20 min), then the 37-details blog through detail #13 (~1 hr).
Run CleanRL's ppo.py unmodified on CartPole-v1. Watch charts/episodic_return in TensorBoard climb to ~500. You now have a known-good baseline on your machine. This is your ground truth for the rest of the week.

**[CORRECTION — "unmodified" does not work.]** On gymnasium 1.3, CleanRL's
`if "final_info" in infos:` block never fires: 0.29 gave a *list of dicts*, 1.3 gives a
*dict of arrays* one level deeper. The run produces `losses/*`, `charts/learning_rate`
and `charts/SPS` but **no `charts/episodic_return` and no `charts/episodic_length`** —
silently. Losses in RL are meaningless (your own checklist says so), so the run looks
fine and tells you nothing. That is exactly what happened on Saturday.

Use the patched copy instead: `reference/ppo_cleanrl_ref.py`, which is upstream
`fe8d8a0` plus exactly three marked hunks (`reference/gym13.patch` is the diff; the
`~/projects/cleanrl` checkout is untouched). Then:

    make ref          # 500k steps, ~4 min on CPU
    make check-ref    # asserts episodic_return EXISTS and ends >= 450

`make check-ref` is the assertion whose absence cost you Saturday. Run it after any
`gymnasium` upgrade.
Set up the repo skeleton:
ppo-nav/
  envs/grid_nav.py       # your custom env
  ppo/core.py            # ActorCritic module
  ppo/buffer.py          # rollout storage + GAE
  ppo/train.py           # main loop
  configs/               # yaml or dataclass hyperparams
  scripts/eval.py, scripts/record.py
  runs/                  # tensorboard

Checkpoint: CleanRL solves CartPole on your machine.

**[CORRECTION — PASSED, on the second attempt.]** `reference/ppo_cleanrl_ref.py` at
500k steps reaches **490** mean episodic return over the last 10% (max 500,
`explained_variance` 0.97). The first attempt did not pass and could not have — see
above. The repo skeleton is also built out considerably beyond the sketch: add
`reference/`, `figures/`, `tests/`, `ppo/config.py`, `ppo/utils.py`,
`envs/adapters.py`, `envs/wrappers.py`, `scripts/train_sb3.py`,
`scripts/plot_curves.py`, `scripts/check_run.py`, and a `Makefile`.

Sunday — write PPO from scratch

Build in this order, testing each piece:

ActorCritic: separate MLP trunks for actor and critic (64-64-tanh), orthogonal init (gain=√2 hidden, gain=0.01 policy head, gain=1.0 value head). No dropout, no batchnorm.
Rollout collection with gymnasium.vector.SyncVectorEnv over 8 envs. Store obs, actions, logprobs, rewards, dones, values as preallocated tensors of shape (num_steps, num_envs, ...).

**[CORRECTION — you must pass `autoreset_mode`.]** gymnasium 1.0 changed the default
vector autoreset to `AutoresetMode.NEXT_STEP`, which injects a transition that never
happened after every episode end. Demonstrated on a 3-step toy env (reward 1/step, obs = t):

    NEXT_STEP:  i=2  obs=2.0  rew=1.0  term=1
                i=3  obs=3.0  rew=0.0  term=0   <-- fake: terminal obs, no reward
    SAME_STEP:  i=2  obs=2.0  rew=1.0  term=1   final_obs=[3.0]
                i=3  obs=0.0  rew=1.0  term=0   <-- clean, next episode starts

CleanRL's loop stores the fake step as real data. On CartPole (500-step episodes) that
is 0.2% and survivable. On GridNav (`max_steps = 4*size = 20`) it is **5%**, and it
teaches the critic `V(goal) ≈ γ·V(start)` instead of ~0 — corrupting precisely the
states this task is about. `ppo/utils.py::make_vector_env` passes
`autoreset_mode=AutoresetMode.SAME_STEP`; `tests/test_vector_api.py` pins the contract
so a future `pip install -U gymnasium` cannot silently reintroduce it.

GAE: backward loop, delta = r + γ·V(s')·(1-done) - V(s), A = delta + γ·λ·(1-done)·A_next, returns = A + V. Handle truncation: when truncated and not terminated, bootstrap with V(final_obs) from info["final_observation"]. Getting this wrong is the #1 silent bug for goal-reaching tasks with step limits.

**[CORRECTION — wrong key, and CleanRL is not your model here.]** Two things:

*The key.* `info["final_observation"]` does not exist in gymnasium 1.3. It is
`infos["final_obs"]` — a vector-level, `dtype=object` array plus an `infos["_final_obs"]`
boolean mask — and it exists **only** under `SAME_STEP`. Under the 1.x default there is
no final observation at all, which is a second reason the correction above is mandatory.

*The divergence.* CleanRL does **not** bootstrap truncation. It sets
`next_done = terminations OR truncations` (`ppo.py:206`) and zeroes the bootstrap on
both, i.e. it treats a time-limit cutoff as if the world ended. So this step is a
**deliberate divergence** from your diff target — flag it (`bootstrap_on_truncation:
bool = True`) or diffing against CleanRL will throw a false alarm here. SB3 *does*
bootstrap, which is what makes it the fair oracle for GridNav.

The clean implementation folds it into the reward so the generic GAE loop needs no
special case: `rewards[step, idx] += gamma * V(final_obs[idx])`. You are right that
this is the #1 silent bug — `tests/test_gae.py` Case G tests it in both directions
(a genuine *termination* must leave the reward untouched).
Update: flatten the batch, shuffle indices, 4 epochs × 4 minibatches. Ratio exp(new_logp - old_logp), clipped surrogate, MSE value loss (optionally clipped), entropy bonus, clip_grad_norm_(0.5).
Logging: episodic return, episodic length, policy loss, value loss, entropy, approx KL, clip fraction, explained variance.

Starting hyperparameters (discrete):

	
total_timesteps	500,000
num_envs / num_steps	8 / 128 (batch 1024)
learning_rate	2.5e-4, linearly annealed
gamma / gae_lambda	0.99 / 0.95
update_epochs / num_minibatches	4 / 4
clip_coef	0.2
ent_coef / vf_coef	0.01 / 0.5
max_grad_norm	0.5
norm_adv	True (per minibatch)

Checkpoint (this is the hard gate): your PPO solves CartPole-v1 to ~500 mean return in ≤150k steps, over 3 different seeds. If two seeds work and one doesn't, that's normal RL variance; if none work, diff your file against CleanRL's function by function. Do not proceed past this gate.

**[CORRECTION — ≤150k is not achievable; use 500k.]** The known-correct reference
cannot hit this target either, so it would have you debugging working code:

| run | steps | mean episodic_return, last 10% |
|---|---|---|
| reference, `num_envs=4` (CleanRL default) | 150k | **315** |
| reference, `num_envs=8` (the value below) | 150k | **273** |
| reference, `num_envs=4` | **500k** | **490** |
| SB3, CleanRL-equivalent hparams, final eval over 30 eps | 150k | **402 ± 104** |

Two independent implementations agree, so this is a property of the hyperparameters,
not a bug. The cause is visible in the diagnostics: `anneal_lr` decays the learning
rate to zero across *whatever budget you give it*, so a short run spends most of its
life at a near-zero LR. At 150k there are only 292 iterations (146 at `num_envs=8`);
`clipfrac` peaks at 0.03 and `approx_kl` at 0.004, both far below the healthy bands in
your own checklist. The updates are simply tiny.

Note `num_envs=8` is *worse* than 4 at a fixed step budget — a bigger batch means fewer
gradient steps.

**Revised gate:** `make cartpole` (`configs/cartpole.yaml`: 500k steps, `num_envs=4`),
≥450 mean return on ≥2 of 3 seeds. ~4 minutes per seed on CPU. `make ref-fast` and
`configs/cartpole_fast.yaml` run 150k for quick iteration — but a *correct*
implementation scores ~315 there, so never judge correctness by it.

Stretch if you finish early: run it on LunarLander-v3 to confirm it handles a harder task.

**[CORRECTION]** box2d is not installed, so LunarLander-v3 will not run. Use
**Acrobot-v1** instead — built in, zero deps: `--env-id Acrobot-v1`. (Solved is about
−100; it is sparse-ish, so it exercises different machinery than CartPole.)

Monday — the navigation environment

Build GridNavEnv yourself. Owning the env is what makes all the later difficulty increases cheap, and it makes your project defensible.

v0 spec:

size×size grid (start at 5×5), agent and goal positions
action_space = Discrete(4) (up/down/left/right)
observation_space: start with Box(low=0, high=1, shape=(2*size*size,)) — two one-hot planes for agent and goal, flattened. This generalizes to more channels later, avoids the Dict-space flattening detour, and works with plain MLPs.
Reward: +1.0 on reaching goal, -0.01 per step (time penalty). Terminate on goal, truncate at max_episode_steps = 4*size.
render_mode="rgb_array" with a simple matplotlib or pygame render.
Register it: gym.register(id="GridNav-v0", entry_point=..., max_episode_steps=...)

**[CORRECTION — three details, all now handled in `envs/grid_nav.py`.]**

*Registration.* `max_episode_steps=4*size` cannot be expressed in a single
`gym.register`, because `size` is a runtime kwarg. Truncation is implemented **inside**
the env and it registers with `max_episode_steps=None`. (`gym.make("GridNav-v0",
max_episode_steps=N)` still layers a `TimeLimit` on top if you want a tighter bound;
both fire and the shorter wins.)

*Render.* Neither matplotlib nor pygame — pygame is not installed, and matplotlib in a
render loop is slow and leaks figures. It is pure numpy with an `np.kron` upscale, plus
an `ansi` mode that prints the grid as `A`/`G`/`#`/`X`/`$`/`.`. That ansi mode is 10
lines and is the single most useful debugging tool here: `make watch` shows you a
policy walking into a wall, which no learning curve will. `metadata["render_fps"] = 6`
is required — `RecordVideo` reads it, and 30fps turns a 20-step episode into a 0.6s blur.

*The `.copy()`.* `buf.reshape(-1)` returns a **view** of the internal buffer. Without a
copy, every observation stored in your rollout buffer aliases and is silently
overwritten by the next step. `tests/test_grid_nav.py::test_obs_is_not_aliased` guards it.

Then, in order:

Run gymnasium.utils.env_checker.check_env on it.
Measure a random-policy baseline — record mean return over 1000 episodes. This is the number you must beat.
Train SB3 PPO on it: PPO("MlpPolicy", "GridNav-v0", verbose=1).learn(200_000). If SB3 can't solve it, the environment is broken (or the reward is unlearnable) — fix that before touching your own code.
Train your PPO on it. Compare learning curves against SB3 on the same axes. This plot is your deliverable.
Record a video of the trained policy with RecordVideo.

**[CORRECTION — steps 1–3 are already done. Measured, 2000 episodes:]**

| policy | mean return | success | mean length | optimality |
|---|---|---|---|---|
| random | 0.177 ± 0.526 | 34.1% | 16.31 | 0.18 |
| **SB3 PPO @200k** | **0.967 ± 0.015** | **100%** | **3.31** | **1.00** |
| shortest path (ceiling) | 0.967 | 100% | — | 1.00 |

Both `check_env`s pass (gymnasium's and SB3's). **SB3 reaches the ceiling**, so the
environment is not merely learnable, it is solvable to optimality — no shaping needed
for v0. That means any failure of your PPO on GridNav is your PPO's fault, which is
the whole point of running the oracle first.

`make baseline` reproduces the random number; `make sb3` the oracle. Note the baseline
lives in `scripts/eval.py --policy random`, not a separate script, so the random,
yours, and SB3 numbers all come from identical measurement code — otherwise they are
not comparable.

Steps 4–5 are yours. `make plot` (your PPO vs SB3 vs random, mean ± std over seeds),
`make record` / `make sheet` / `make watch` for video, contact sheet and ascii.

Sparse-reward escape hatch: if a 5×5 with random start/goal doesn't learn, add potential-based shaping: r += γ·Φ(s') - Φ(s) where Φ(s) = -manhattan_distance(agent, goal). This is policy-invariant (Ng et al. 1999), so it's a principled fix, not a hack — and it's a good thing to mention in a writeup.

**[CORRECTION — implemented, with the caveat that makes it actually invariant.]**
`--env.shaping true`, or `configs/gridnav_shaped.yaml`. Policy invariance requires two
things your one-liner omits, and both are silent when wrong:

1. **Φ(terminal) := 0.** Using the real potential at the terminal state breaks the
   telescoping and changes the optimal policy.
2. **The shaping γ must equal the agent's γ.** `ppo/config.py` asserts this at startup
   rather than letting it drift.

`tests/test_grid_nav.py::test_shaping_is_policy_invariant` checks the telescoping sum
directly. Note you probably will not need this: SB3 solves v0 unshaped to optimality.
If learning looks *too* easy, tighten `max_steps` to `2*size` rather than growing the grid.

Checkpoint: your PPO ≈ SB3 PPO on GridNav-v0, both well above the random baseline.

**[CORRECTION — concretely:]** ≫ 0.177 (random), approaching 0.967 (SB3 and the
shortest-path ceiling). Report `optimality_ratio` from `scripts/eval.py` — it is a more
honest headline number than raw return, since it is normalised by the achievable best.

Tuesday — difficulty ramp + writeup

Add features one at a time, each behind a config flag, retraining after each:

Reward tiles — a rewards plane in the observation; tiles give +r once when stepped on, then decay to zero. Tests credit assignment over detours.
Obstacles / impassable tiles — a walls plane; movement into a wall is a no-op (plus small penalty). Start with a fixed maze, then randomize per-episode.
Hazard tiles — stepping on lava gives -1 and terminates. This is the "constraint" version. Track a separate cost metric alongside reward — that's the on-ramp to constrained RL (Lagrangian PPO / PPO-Lagrangian) if the project goes that way.
Moving destination — goal takes a random walk every k steps. This is the biggest jump: it forces the policy to actually condition on the goal channel rather than memorize a fixed target. Two experiments worth running: (a) how does performance degrade as the goal's movement rate increases? (b) does a policy trained on a static goal transfer zero-shot to a moving one?
Grid size scaling — 5×5 → 8×8 → 12×12. Evaluate generalization to unseen layouts.

**[CORRECTION — all five are already wired, so Tuesday is config-only, zero code.]**
`GridNavConfig` carries `n_reward_tiles`, `n_walls`/`wall_bump_penalty`,
`n_hazards`/`hazard_reward`/`hazard_terminates`, `goal_move_every` and `size`, and the
observation planes are derived from the config, so enabling a feature adds its channel
automatically. Pre-written: `configs/gridnav_hazards.yaml`,
`configs/gridnav_moving_goal.yaml`, `configs/gridnav_8x8.yaml`.

Two details worth knowing:
* The reward-tile plane holds `remaining/value ∈ [0,1]`, not a binary mask, so
  consumption is **observable** — otherwise the credit-assignment experiment is
  partially observed and you are measuring the wrong thing.
* Hazards emit `info["cost"]` separately from reward, and `EpisodeCostWrapper`
  accumulates it. `make plot --metric cost` gives you the constraint figure for free.
  Keeping cost out of the reward is exactly what makes this the on-ramp to
  PPO-Lagrangian rather than a hand-tuned penalty.

For the generalization experiment, `scripts/eval.py` deliberately loads the env config
from the checkpoint, so you cannot *accidentally* evaluate a 5×5-trained policy on 8×8
— you have to pass `--env.size 8` explicitly, which is the experiment.

Budget the last 2–3 hours for the writeup: learning curves (mean ± std over 3 seeds), the SB3 comparison, an ablation or two (no-GAE vs GAE, entropy coefficient sweep), videos, and a "what broke and how I found it" section.

**[CORRECTION — your "what broke" section already has its best entry, from setup:]**
*CleanRL's PPO silently logged no episodic return at all on gymnasium 1.3, and trained
on a fabricated transition after every episode. Nothing crashed; the TensorBoard run
looked healthy. Finding it required understanding `AutoresetMode`, and the fix was
three lines.* That is a genuinely good story — it is concrete, it is about a real
version-migration failure mode, and it demonstrates the debugging discipline the rest
of the plan preaches. Write it up while the details are fresh.

Ablation note: "no-GAE vs GAE" is cheap here — set `gae_lambda: 1.0` for
Monte-Carlo-style advantages and compare against 0.95. `tests/test_gae.py` Case C pins
that this degenerates to the return-to-go, so you know the comparison is meaningful.

If you're behind on Tuesday: ship items 1–2 only and write up properly. A clean, verified PPO on two task variants with proper seeding beats five half-trained variants.

Environments
A. Sanity-check envs (verify the algorithm)
Env	Why
CartPole-v1	The gate. Discrete, 4-dim obs, solved ≈500. Non-negotiable first step. **[CORRECTION: needs 500k steps, not 150k — see the Sunday checkpoint.]**
Acrobot-v1	Sparse-ish reward, still trivial. Good second check. **[Promoted to the stretch env, since box2d is unavailable.]**
LunarLander-v3	Harder discrete. This is what the Verstraete article uses. **[CORRECTION: needs `gymnasium[box2d]`, which needs swig to build. Not installed. Skip.]**
Pendulum-v1	Your first continuous-action test (Gaussian policy, state-independent log-std).
MountainCar-v0	Deliberately hard exploration — useful as a negative control. Vanilla PPO usually fails; that's informative.
B. Grid / navigation (closest to your task)
Env	Notes
Your GridNavEnv	The core deliverable. Full control over tiles, goals, constraints.
FrozenLake-v1	Built-in, discrete-obs gridworld with is_slippery for stochastic dynamics. Zero setup.
MiniGrid (pip install minigrid)	Farama's gridworld suite. 
Gymnasium
 Directly matches your roadmap: Empty (basic nav), FourRooms, LavaGapS7 (impassable/hazard tiles), Dynamic-Obstacles (moving hazards), DoorKey (subgoals), KeyCorridor. Partial observability by default — use ImgObsWrapper + FlatObsWrapper for a fair MLP comparison, or a small CNN.
gym-simplegrid	Minimal grid, map given as strings of 0/1 for free/wall. Handy as a reference implementation for your own env.
MiniWorld	3D first-person version of the same navigation tasks. Natural "phase 2" if you want visual observations.
C. Continuous-control navigation (robot-flavored)
Env	Notes
PointMaze (gymnasium-robotics)	The best match to "robot navigates to destination" in continuous control. 2D force actions on a ball, goal-aware Dict observation with desired_goal, custom maze_map passed as a nested list, and both sparse (PointMaze_UMaze-v3) and dense (...Dense-v3) reward variants. 
Farama
 Crucially: the task is continuing — when the agent reaches the goal a new random goal is generated without resetting position, 
Farama
 which is exactly your "moving destination" requirement, off the shelf. Needs MuJoCo.
AntMaze	Same mazes, quadruped robot. Much harder — locomotion + navigation. Stretch goal only.
FetchReach-v4 / FetchPush-v4	7-DoF arm reaching a target. Goal-conditioned. Note: sparse Fetch tasks usually need HER, which PPO doesn't support — use the dense variants.
MuJoCo Ant-v5, Walker2d-v5	Locomotion, not navigation, but standard PPO benchmarks. Sobrino's article uses Walker2d.
D. Constraints / safety (for your "constraints on tiles" phase)
Env	Notes
Safety-Gymnasium	The right benchmark once constraints become first-class. Provides Point, Car, Doggo, racecar and ant robots across goal/button/push/circle tasks with explicit safety constraints. 
arxiv
 Start with SafetyPointGoal1-v0. Returns a separate cost signal — pairs with PPO-Lagrangian.
safe-control-gym	PyBullet CartPole and quadrotor with symbolic a-priori dynamics and constraints. 
Gymnasium
 More control-theory flavored.
E. Further afield

highway-env (driving, discrete meta-actions), PyFlyt / gym-pybullet-drones (UAV navigation), PettingZoo (multi-agent, if two robots ever need to coordinate), Metaworld (multi-task manipulation).

My recommendation: custom GridNavEnv as the primary, MiniGrid as the off-the-shelf comparison, PointMaze as the continuous-control extension. That trio covers your entire stated roadmap without ever needing a fourth setup.

**[CORRECTION — swapping envs is cheap by construction, with one exception.]**
`ppo/train.py` never imports `envs`; it takes `--env-id` and goes through `gym.make`,
and `ActorCritic` reads its dimensions off the spaces. `envs/adapters.py` applies
`FlattenObservation` + `DtypeObservation(float32)` when the space is not already a flat
float32 Box, which covers every shape you would meet:

| env | native obs space | after the adapter |
|---|---|---|
| `GridNav-v0` | `Box(0,1,(50,))` float32 | unchanged (no-op) |
| `FrozenLake-v1` | `Discrete(16)` | `Box(0,1,(16,))` — auto one-hot |
| MiniGrid | `Dict{image, direction, mission}` | `Box(...,(151,))` |

So MiniGrid/FrozenLake are a YAML change (MiniGrid needs `pip install minigrid`, not
currently installed). `tests/test_vector_api.py::test_adapter_makes_a_foreign_env_mlp_ready`
guards this.

**The exception:** continuous *action* spaces (PointMaze, Pendulum) are not free. They
need a Gaussian head — `actor_logstd` as an `nn.Parameter`, `Normal(mean, std)`,
`.sum(1)` on log-prob and entropy. That is ~20 lines in `ppo/core.py`, and
`~/projects/cleanrl/cleanrl/ppo_continuous_action.py` is the exact template. Noted as
an extension point rather than pre-built, since v0 is discrete.

Debugging checklist (tape this to your monitor)

When your agent isn't learning, check in this order:

Is episodic_return rising? Losses in RL are meaningless — policy loss goes to ~0 whether you're learning or not. Only return matters.
explained_variance of the critic. Should climb toward 1. If it's near 0 or negative, your critic is useless and your advantages are noise. Usually a returns/GAE bug.
approx_kl. Should hover ~0.01–0.03. If it spikes above ~0.1, updates are too aggressive — lower LR or add early stopping on KL.
clipfrac. Roughly 0.05–0.3. If ~0, updates are doing nothing; if ~1, they're way too big.
Entropy. Should decrease slowly. Collapsing to 0 in the first few thousand steps = premature determinism, raise ent_coef.
Are you actually beating a random policy? Measure it. Easy to fool yourself.
Truncation bootstrapping. Say it with me: terminated and truncated are different things.
Seeds. Always run 3+. A single seed tells you nothing about whether it works.
Obs scaling. Keep observations roughly in [-1, 1]. One-hot planes are already fine; raw coordinates on a 20×20 grid are not.

**[ADDITIONS to the checklist, learned during setup.]**

0. **Check the chart you are relying on actually exists.** Ahead of everything else.
   A missing tag looks identical to a flat one if you never look at the tag list.
   `python scripts/check_run.py --pattern 'runs/<glob>' --require charts/episodic_return`.
   This is the check that would have caught Saturday.
10. **Run the unit tests before the training run.** `pytest tests/test_gae.py` takes
    3 seconds; a bad GAE costs you an afternoon of staring at curves. The spec was
    mutation-tested — the `dones[t]` vs `dones[t+1]` off-by-one, a missing truncation
    bootstrap, minibatch sampling with replacement, a wrong policy-head init gain,
    resampling actions in the update, and a flipped `explained_variance` sign are each
    caught by 1–4 tests.
11. **Watch the policy, don't just read charts.** `make watch CKPT=...` prints the grid
    each step. Seeing the agent oscillate between two cells tells you more in ten
    seconds than `approx_kl` will.
12. **Beware the LR schedule when shortening a run.** `anneal_lr` decays to zero across
    *whatever* `total_timesteps` you pass, so cutting the budget does not just truncate
    the curve — it changes the whole optimisation trajectory. This is what makes the
    150k CartPole gate unreachable.

**A note on your point 1.** It is the most important line in this document and it is
worth stating even more strongly: the Saturday run had *perfectly reasonable-looking*
`losses/policy_loss`, `losses/value_loss`, `losses/entropy` and `charts/SPS`. Every one
of them was real. The agent was also learning. But without `episodic_return` there was
no way to know that, and no way to know it *wasn't*. Losses are not weak evidence in
RL — they are no evidence.
