"""Observation adapters — what keeps the PPO code from marrying GridNav.

`ppo/train.py` never imports `envs`. It takes `--env-id` and goes through
`gym.make`, and `ActorCritic` reads its dimensions off the spaces. The only
thing standing between "works on GridNav" and "works on any discrete-action
gymnasium env" is that an MLP needs a flat float32 vector, and not every env
gives you one.

`FlattenObservation` handles all three shapes you are likely to meet:

    GridNav-v0      Box(0, 1, (50,)) float32   -> unchanged
    FrozenLake-v1   Discrete(16)               -> Box(0, 1, (16,))   auto one-hot
    MiniGrid        Dict{image, direction, ..} -> Box(..., (151,))

It emits int64 for the Discrete and Dict cases, hence the dtype cast -- torch
will not accept an int64 observation into a float Linear layer.

Continuous ACTION spaces are a different matter and are NOT handled here: they
need a Gaussian policy head (`actor_logstd` as an `nn.Parameter`, `Normal`,
`.sum(1)` on log-prob and entropy), which is ~20 lines in `ppo/core.py`. See
`~/projects/cleanrl/cleanrl/ppo_continuous_action.py` for the template.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces


def needs_flattening(space: spaces.Space) -> bool:
    """True if `space` is not already a flat, float32 Box."""
    return not (
        isinstance(space, spaces.Box) and len(space.shape) == 1 and space.dtype == np.float32
    )


def adapt_observations(env: gym.Env) -> gym.Env:
    """Make `env`'s observations a flat float32 vector, if they are not already.

    A no-op for GridNav-v0 and the classic-control envs, so it costs nothing to
    apply unconditionally in `make_env`.
    """
    if not needs_flattening(env.observation_space):
        return env
    if not isinstance(env.observation_space, spaces.Box) or len(env.observation_space.shape) > 1:
        env = gym.wrappers.FlattenObservation(env)
    if env.observation_space.dtype != np.float32:
        env = gym.wrappers.DtypeObservation(env, dtype=np.float32)
    return env
