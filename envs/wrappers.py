"""Extra wrappers.

`EpisodeCostWrapper` exists for the Tuesday hazard phase. `RecordEpisodeStatistics`
tracks reward only, but a constrained-RL setup needs the cost signal accumulated
and reported *separately* from reward -- that separation is the whole point of
the constrained formulation (maximise return subject to E[cost] <= d, rather
than folding the constraint into the reward with a hand-tuned penalty).
"""

from __future__ import annotations

import gymnasium as gym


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
