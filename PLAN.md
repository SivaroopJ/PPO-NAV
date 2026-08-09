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
Read Sobrino's article for the TRPO→PPO intuition (~20 min), then the 37-details blog through detail #13 (~1 hr).
Run CleanRL's ppo.py unmodified on CartPole-v1. Watch charts/episodic_return in TensorBoard climb to ~500. You now have a known-good baseline on your machine. This is your ground truth for the rest of the week.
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

Sunday — write PPO from scratch

Build in this order, testing each piece:

ActorCritic: separate MLP trunks for actor and critic (64-64-tanh), orthogonal init (gain=√2 hidden, gain=0.01 policy head, gain=1.0 value head). No dropout, no batchnorm.
Rollout collection with gymnasium.vector.SyncVectorEnv over 8 envs. Store obs, actions, logprobs, rewards, dones, values as preallocated tensors of shape (num_steps, num_envs, ...).
GAE: backward loop, delta = r + γ·V(s')·(1-done) - V(s), A = delta + γ·λ·(1-done)·A_next, returns = A + V. Handle truncation: when truncated and not terminated, bootstrap with V(final_obs) from info["final_observation"]. Getting this wrong is the #1 silent bug for goal-reaching tasks with step limits.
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

Stretch if you finish early: run it on LunarLander-v3 to confirm it handles a harder task.

Monday — the navigation environment

Build GridNavEnv yourself. Owning the env is what makes all the later difficulty increases cheap, and it makes your project defensible.

v0 spec:

size×size grid (start at 5×5), agent and goal positions
action_space = Discrete(4) (up/down/left/right)
observation_space: start with Box(low=0, high=1, shape=(2*size*size,)) — two one-hot planes for agent and goal, flattened. This generalizes to more channels later, avoids the Dict-space flattening detour, and works with plain MLPs.
Reward: +1.0 on reaching goal, -0.01 per step (time penalty). Terminate on goal, truncate at max_episode_steps = 4*size.
render_mode="rgb_array" with a simple matplotlib or pygame render.
Register it: gym.register(id="GridNav-v0", entry_point=..., max_episode_steps=...)

Then, in order:

Run gymnasium.utils.env_checker.check_env on it.
Measure a random-policy baseline — record mean return over 1000 episodes. This is the number you must beat.
Train SB3 PPO on it: PPO("MlpPolicy", "GridNav-v0", verbose=1).learn(200_000). If SB3 can't solve it, the environment is broken (or the reward is unlearnable) — fix that before touching your own code.
Train your PPO on it. Compare learning curves against SB3 on the same axes. This plot is your deliverable.
Record a video of the trained policy with RecordVideo.

Sparse-reward escape hatch: if a 5×5 with random start/goal doesn't learn, add potential-based shaping: r += γ·Φ(s') - Φ(s) where Φ(s) = -manhattan_distance(agent, goal). This is policy-invariant (Ng et al. 1999), so it's a principled fix, not a hack — and it's a good thing to mention in a writeup.

Checkpoint: your PPO ≈ SB3 PPO on GridNav-v0, both well above the random baseline.

Tuesday — difficulty ramp + writeup

Add features one at a time, each behind a config flag, retraining after each:

Reward tiles — a rewards plane in the observation; tiles give +r once when stepped on, then decay to zero. Tests credit assignment over detours.
Obstacles / impassable tiles — a walls plane; movement into a wall is a no-op (plus small penalty). Start with a fixed maze, then randomize per-episode.
Hazard tiles — stepping on lava gives -1 and terminates. This is the "constraint" version. Track a separate cost metric alongside reward — that's the on-ramp to constrained RL (Lagrangian PPO / PPO-Lagrangian) if the project goes that way.
Moving destination — goal takes a random walk every k steps. This is the biggest jump: it forces the policy to actually condition on the goal channel rather than memorize a fixed target. Two experiments worth running: (a) how does performance degrade as the goal's movement rate increases? (b) does a policy trained on a static goal transfer zero-shot to a moving one?
Grid size scaling — 5×5 → 8×8 → 12×12. Evaluate generalization to unseen layouts.

Budget the last 2–3 hours for the writeup: learning curves (mean ± std over 3 seeds), the SB3 comparison, an ablation or two (no-GAE vs GAE, entropy coefficient sweep), videos, and a "what broke and how I found it" section.

If you're behind on Tuesday: ship items 1–2 only and write up properly. A clean, verified PPO on two task variants with proper seeding beats five half-trained variants.

Environments
A. Sanity-check envs (verify the algorithm)
Env	Why
CartPole-v1	The gate. Discrete, 4-dim obs, solved ≈500. Non-negotiable first step.
Acrobot-v1	Sparse-ish reward, still trivial. Good second check.
LunarLander-v3	Harder discrete. This is what the Verstraete article uses.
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
