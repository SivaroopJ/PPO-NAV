"""SB3 PPO oracle. GIVEN — you do not need to edit this.

    python scripts/train_sb3.py --config configs/gridnav_v0.yaml --seed 1
    make sb3      # 3 seeds

Why this exists: PLAN.md's core strategy is never to debug a new algorithm and a
new environment at the same time. SB3's PPO is known-correct, so if SB3 cannot
learn GridNav, the ENVIRONMENT is broken and no amount of staring at your GAE
will help. Run this before blaming your own code.

It reads the SAME YAML as ppo/train.py and translates to SB3's parameter names,
so "identical hyperparameters" is enforced by code rather than by hand.

Two things that make the comparison fair, and are easy to get wrong:

  * SB3's `batch_size` is the MINIBATCH size, not the rollout batch. cleanrl's
    batch is num_envs*num_steps = 1024, and its minibatch is 1024/4 = 256. Pass
    256. Passing 1024 silently gives SB3 one giant minibatch and four times
    fewer gradient steps, which invalidates the whole comparison.
  * SB3 already bootstraps on truncation (via `terminal_observation`), which is
    exactly why it is a fair oracle for our `bootstrap_on_truncation=True`.
    cleanrl does NOT, so cleanrl is not the right yardstick for GridNav.

SB3 uses its own DummyVecEnv with 0.29-style same-step autoreset internally, so
none of the gymnasium AutoresetMode business applies here.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecNormalize

import sys

# This repo's packages must win over the editable install, which points at
# whichever checkout ran `make setup`. `python -m ppo.train` puts CWD on the path
# and is unaffected, but `python scripts/eval.py` puts scripts/ there instead and
# then falls through to site-packages -- so a script run inside a git worktree
# silently imported ANOTHER branch's envs/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import envs  # noqa: F401  -- registers GridNav-v0
from envs.adapters import adapt_observations
from envs.wrappers import RewardModeWrapper
from ppo.config import parse_args, save_config


def main() -> Path:
    args = parse_args()
    run_dir = Path("runs") / f"sb3__{args.env_id}__{args.seed}__{int(time.time())}"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(args, run_dir / "config.yaml")

    if args.env_id.startswith(("PointMaze", "AntMaze")):
        import gymnasium as gym
        import gymnasium_robotics

        gym.register_envs(gymnasium_robotics)

    env_kwargs = (
        asdict(args.env) if args.env_id.startswith("GridNav") else dict(args.env_kwargs)
    )
    # Flatten Dict observations here rather than switching SB3 to
    # MultiInputPolicy: it puts BOTH agents on byte-identical 8-dim inputs, and
    # a comparison where the oracle sees a different observation is not a
    # comparison. adapt_observations is a no-op on GridNav and classic control.
    # The oracle must be trained on the SAME reward, in the same wrapper order as
    # ppo/utils.py::make_env: substitute the reward first, on the raw env, then
    # flatten. An oracle optimising a different objective validates nothing --
    # "a handicapped oracle is worse than no oracle" (RESULTS_POINTMAZE.md §2).
    def wrap(env):
        if args.reward_mode != "native":
            env = RewardModeWrapper(env, args.reward_mode, args.reward_scale)
        return adapt_observations(env)

    vec_env = make_vec_env(
        args.env_id,
        n_envs=args.num_envs,
        seed=args.seed,
        env_kwargs=env_kwargs,
        wrapper_class=wrap,
    )
    if args.normalize_obs or args.normalize_reward:
        # Our side normalises per sub-env inside make_env; SB3's equivalent is
        # VecNormalize. Same statistics, same clip bounds -- see ppo/utils.py.
        vec_env = VecNormalize(
            vec_env,
            norm_obs=args.normalize_obs,
            norm_reward=args.normalize_reward,
            clip_obs=10.0,
            clip_reward=10.0,
            gamma=args.gamma,
        )

    model = PPO(
        "MlpPolicy",
        vec_env,
        seed=args.seed,
        verbose=1,
        device="cpu",  # explicit: SB3 warns and downgrades MlpPolicy to CPU anyway
        n_steps=args.num_steps,  # PER ENV, same meaning as cleanrl's num_steps
        batch_size=args.batch_size // args.num_minibatches,  # MINIBATCH -- see docstring
        n_epochs=args.update_epochs,
        # SB3's schedule takes progress_remaining in [1, 0], matching cleanrl's
        # frac = 1 - (iteration - 1) / num_iterations.
        learning_rate=(
            (lambda p: p * args.learning_rate) if args.anneal_lr else args.learning_rate
        ),
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_coef,
        clip_range_vf=args.clip_coef if args.clip_vloss else None,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        normalize_advantage=args.norm_adv,
        target_kl=args.target_kl,
        # These ARE SB3's defaults, but defaults drift between versions and this
        # is a comparison -- state them.
        policy_kwargs=dict(
            net_arch=dict(pi=[64, 64], vf=[64, 64]),
            activation_fn=nn.Tanh,
            ortho_init=True,
        ),
    )
    # csv -> progress.csv, which scripts/plot_curves.py reads.
    model.set_logger(configure(str(run_dir), ["stdout", "csv", "tensorboard"]))
    model.learn(total_timesteps=args.total_timesteps, progress_bar=False)
    model.save(str(run_dir / "model.zip"))
    if isinstance(vec_env, VecNormalize):
        # Same reason our checkpoint carries obs_rms: without these statistics
        # the saved policy evaluates a different function than it trained.
        vec_env.save(str(run_dir / "vecnormalize.pkl"))
    print(f"done: {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
