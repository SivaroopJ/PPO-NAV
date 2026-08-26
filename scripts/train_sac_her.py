#!/usr/bin/env python
"""ARCHITECTURE A -- KNOWN_DENSE_REWARD_REPRODUCTION.

This is a REPRODUCTION, not our contribution.

METHOD: Soft Actor-Critic + Hindsight Experience Replay.
  * SAC     -- Haarnoja et al. 2018, "Soft Actor-Critic".
  * HER     -- Andrychowicz et al. 2017, "Hindsight Experience Replay".
  * Implementation: stable-baselines3 2.9.0 `SAC` + `HerReplayBuffer` (official).

WHY THIS METHOD. PointMaze is a goal-conditioned continuous-control navigation
task with a Dict observation of (observation, achieved_goal, desired_goal). That
is precisely the interface HER was designed for, and SAC+HER is the reference
off-policy solution the gymnasium-robotics maze environments document. It is a
known-strong baseline with an official implementation, which is what section 3 of
the brief asks for -- as opposed to a method we would have to approximate.

REWARD. The DENSE variant is used and is taken verbatim from the environment, not
invented here: `gymnasium_robotics/envs/maze/maze_v4.py:375-382` returns
`exp(-||achieved - desired||)` for `reward_type="dense"`, which is the
`PointMaze_*Dense-v3` registrations. No shaping of our own is added.

DOCUMENTED DEVIATIONS from a canonical SAC+HER setup:
  1. `continuing_task=True` for the dense arm. This is NOT cosmetic and it is the
     one substantive deviation. `MD_files/week2/RESULTS_POINTMAZE.md` section 4
     measured that dense reward WITH `continuing_task=False` makes return a
     perverse objective -- reaching the goal ends the episode and forfeits the
     remaining reward, and both our agent and the SB3 oracle learned to loiter
     beside the goal rather than enter it. `continuing_task=True` is the setting
     under which the dense reward is a sane objective, and it is what the
     D4RL/Minari maze datasets use.
  2. Hyperparameters are SB3 defaults except those listed in `main()`. We do not
     have a published SAC+HER hyperparameter table for these exact maps.

Success is measured by the project's own `scripts/eval.py` conventions so the
number is comparable with every other arm.

    python scripts/train_sac_her.py --env-id PointMaze_MediumDense-v3 --seed 1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gymnasium as gym  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--env-id", default="PointMaze_MediumDense-v3")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--total-timesteps", type=int, default=300_000)
    p.add_argument("--continuing-task", type=lambda s: s.lower() == "true", default=True)
    p.add_argument("--n-sampled-goal", type=int, default=4)
    p.add_argument("--learning-starts", type=int, default=1000)
    p.add_argument("--out", default=None)
    p.add_argument("--config-env", default=None,
                   help="Training YAML whose `cconstraint` block defines the forbidden "
                        "regions. Without it this arm runs UNCONSTRAINED, which is what "
                        "every run before 2026-08-25 did.")
    a = p.parse_args()

    import gymnasium_robotics  # noqa: F401
    from stable_baselines3 import SAC
    from stable_baselines3.common.logger import configure
    from stable_baselines3.her import HerReplayBuffer

    gym.register_envs(gymnasium_robotics)
    env = gym.make(a.env_id, continuing_task=a.continuing_task)

    # CONSTRAINTS. Absent `--config-env` this arm is UNCONSTRAINED and its
    # `mean_cost` is vacuous rather than excellent -- there is simply nothing to
    # violate. Every run before 2026-08-25 was in that state, which made the
    # dense arm a NAVIGATION result that could not be compared with the
    # constrained sparse arms.
    #
    # Wrapper order matches ppo/utils.py::make_env and scripts/eval.py: the
    # constraint wrapper goes innermost, before any observation adaptation, so it
    # still sees the Dict observation and `obs["achieved_goal"]` is the agent xy.
    # Both wrappers are HER-safe -- the constraint wrapper redeclares its space as
    # a Dict and only ever grows the "observation" entry, leaving achieved_goal /
    # desired_goal untouched, which is all MultiInputPolicy and HerReplayBuffer
    # require.
    cconstraint = None
    if a.config_env:
        from ppo.config import parse_args as parse_train_args

        cconstraint = parse_train_args(["--config", a.config_env]).cconstraint
        if cconstraint.goal_reward != 1.0 and "Dense" in a.env_id:
            # Mirrors ppo/config.py's check. `Args.finalize` is not called on this
            # path, so the guard has to be repeated rather than inherited:
            # goal_reward scales the TASK reward, which is only "the payout at the
            # destination" on a sparse env. On a dense one it would scale the
            # per-step reward everywhere.
            raise SystemExit(
                f"cconstraint.goal_reward={cconstraint.goal_reward} scales the task "
                f"reward, which is only meaningful on a SPARSE env; {a.env_id} is "
                f"dense. Use goal_reward: 1.0 or the unsuffixed id."
            )
        if cconstraint.shape == "potential":
            raise SystemExit(
                "cconstraint.shape='potential' is not supported on the SAC+HER arm "
                "yet: the shaping term needs Phi(s), which compute_reward is not "
                "given, so it would be dropped on HER's relabelled transitions. "
                "Carry Phi through info with copy_info_dict=True first."
            )
        if cconstraint.enabled:
            from envs.continuous_constraints import ContinuousConstraintWrapper
            from envs.wrappers import EpisodeCostWrapper

            env = ContinuousConstraintWrapper(env, cconstraint)
            env = EpisodeCostWrapper(env)
            print(f"constrained: {len(cconstraint.boxes)} boxes, "
                  f"shape={cconstraint.shape}, from {a.config_env}")

    # HER relabels goals from a COMPLETED episode, so `HerReplayBuffer.sample`
    # raises outright if the first gradient step is taken before any episode has
    # finished ("Unable to sample before the end of the first episode"). With
    # continuing_task=True nothing ever terminates, so an episode is exactly
    # `max_episode_steps` long: 600 on Medium, 800 on Large. Clamp rather than
    # trust the CLI default, because the failure is a hard crash several minutes
    # into a run rather than a warning at startup.
    horizon = env.spec.max_episode_steps or 0
    learning_starts = max(a.learning_starts, horizon + 1)
    if learning_starts != a.learning_starts:
        print(f"learning_starts raised {a.learning_starts} -> {learning_starts} "
              f"(episode horizon {horizon}; HER cannot sample before one completes)")

    run_dir = Path(a.out or f"runs/sacher__{a.env_id}__{a.seed}__{int(time.time())}")
    run_dir.mkdir(parents=True, exist_ok=True)

    model = SAC(
        "MultiInputPolicy",          # Dict obs: HER needs achieved/desired goal
        env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(
            n_sampled_goal=a.n_sampled_goal,
            goal_selection_strategy="future",   # the strategy the HER paper reports best
        ),
        learning_starts=learning_starts,
        seed=a.seed,
        verbose=1,
        device="cpu",                # 64-wide MLPs; see MD_files/GPU_NOTES.md
    )
    model.set_logger(configure(str(run_dir), ["stdout", "csv", "tensorboard"]))
    model.learn(total_timesteps=a.total_timesteps, progress_bar=False)
    model.save(str(run_dir / "model.zip"))

    (run_dir / "method.json").write_text(json.dumps({
        "label": "KNOWN_DENSE_REWARD_REPRODUCTION",
        "algorithm": "SAC+HER (stable-baselines3 2.9.0, official)",
        "references": [
            "Haarnoja et al. 2018, Soft Actor-Critic",
            "Andrychowicz et al. 2017, Hindsight Experience Replay",
        ],
        "env_id": a.env_id,
        "reward": "dense: exp(-||achieved-desired||), maze_v4.py:375-382, taken verbatim",
        "continuing_task": a.continuing_task,
        "deviation": ("continuing_task=True -- dense reward with continuing_task=False "
                      "makes return perverse (RESULTS_POINTMAZE.md section 4)"),
        "seed": a.seed, "total_timesteps": a.total_timesteps,
        "learning_starts": learning_starts,
        # Recorded so evaluation can be pointed at the SAME constrained task. A
        # SAC model.zip carries no `args`, so scripts/eval.py cannot recover this
        # from the checkpoint -- it must be passed as --config-env explicitly.
        "config_env": a.config_env,
        "constrained": bool(cconstraint and cconstraint.enabled),
        "cconstraint_shape": (cconstraint.shape if cconstraint else None),
        "n_sampled_goal": a.n_sampled_goal,
        "hyperparameters": "stable-baselines3 SAC defaults except those listed here",
    }, indent=2))
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()
