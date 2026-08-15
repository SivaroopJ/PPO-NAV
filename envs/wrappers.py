"""Extra wrappers.

`EpisodeCostWrapper` exists for the Tuesday hazard phase. `RecordEpisodeStatistics`
tracks reward only, but a constrained-RL setup needs the cost signal accumulated
and reported *separately* from reward -- that separation is the whole point of
the constrained formulation (maximise return subject to E[cost] <= d, rather
than folding the constraint into the reward with a hand-tuned penalty).

`RewardModeWrapper` replaces the environment's reward with one derived from the
goal-reached flag, which is what makes PointMaze's objective honest again. See
its docstring.
"""

from __future__ import annotations

import gymnasium as gym

REWARD_MODES = ("native", "goal_bonus", "step_cost")


def goal_reached(info: dict) -> bool:
    """Read the goal flag under either project convention.

    PointMaze emits `success`; GridNav emits `is_success`. `ppo/utils.py::Logger`
    already tries them in this order, and disagreeing about the order is how the
    project lost a success curve to a flat zero line once already
    (RESULTS_POINTMAZE.md section 6, "the project's third missing-series incident").
    """
    return bool(info.get("success", info.get("is_success", False)))


class RewardModeWrapper(gym.Wrapper):
    """Replace the reward with one derived from the goal-reached flag.

    Why this exists
    ---------------
    `RESULTS_POINTMAZE.md` section 4 established that PointMaze's DENSE reward is
    a perverse objective. It pays `exp(-distance)` in (0, 1] every step with no
    step penalty, so under `continuing_task=False` reaching the goal terminates
    the episode and FORFEITS the rest of the reward. A policy that parks just
    outside the 0.45 goal radius and idles for 300 steps scores far more than one
    that finishes in 27. Both our PPO and SB3 independently learned to loiter,
    and every change that improved the optimiser lowered the success rate.

    Both modes here remove that incentive completely:

    * ``goal_bonus`` -- 1.0 on the goal step, 0.0 elsewhere. Episodic return is
      exactly 1 if the goal was reached and 0 otherwise, so RETURN IS THE SUCCESS
      RATE. On the sparse PointMaze ids this reproduces the native reward
      exactly, which is a useful self-check (see tests/test_reward_modes.py).
    * ``step_cost`` -- 0.0 on the goal step, -1.0 elsewhere. Episodic return is
      exactly minus the time to the goal, so MAXIMISING RETURN IS MINIMISING TIME.

    Deriving from the flag rather than shifting the underlying reward keeps the
    wrapper env-agnostic and independently testable, and means the two modes
    cannot silently disagree about what "reached" means.

    Note for `step_cost`: never combine it with `normalize_reward`. The reward is
    a constant -1 everywhere except one step, so a running-std normaliser divides
    by roughly zero. `ppo/config.py::finalize` raises rather than let that happen.
    """

    def __init__(self, env: gym.Env, mode: str = "native", scale: float = 1.0):
        super().__init__(env)
        if mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}, got {mode!r}")
        if scale <= 0.0:
            raise ValueError(f"reward_scale must be > 0, got {scale}")
        self.mode = mode
        self.scale = scale

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.mode != "native":
            reached = float(goal_reached(info))
            reward = reached if self.mode == "goal_bonus" else reached - 1.0
            # `scale` multiplies the substituted reward. It exists to test one
            # specific hypothesis (RESULTS_POINTMAZE_SPARSE.md section 3): that
            # step_cost learns worse than goal_bonus because its RETURN SCALE
            # (~-122) dominates the gradient budget, not because of its density.
            # Scaling by 1/max_episode_steps puts returns in [-1, 0], matching
            # goal_bonus's range while keeping a reward on every step.
            # A positive scale cannot change the optimal policy: it is a positive
            # affine transform of the objective.
            reward *= self.scale
        return obs, reward, terminated, truncated, info


class EpisodeCostWrapper(gym.Wrapper):
    """Accumulate ``info["cost"]`` over an episode and emit it at episode end.

    Adds ``info["episode_cost"]`` on the terminating/truncating step. Pairs with
    a Lagrangian PPO variant later; for now it just gives `eval.py` and the
    ``--metric cost`` figure something to read.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._cost = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._cost = 0.0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._cost += float(info.get("cost", 0.0))
        if terminated or truncated:
            info["episode_cost"] = self._cost
            self._cost = 0.0
        return obs, reward, terminated, truncated, info
