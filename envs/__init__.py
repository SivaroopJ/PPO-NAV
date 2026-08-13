"""Importing this package registers the GridNav environments with gymnasium.

    import envs            # noqa: F401  -- side effect: gym.make("GridNav-v0") works

`max_episode_steps` is deliberately left as None: truncation happens inside the
env because the limit must be `4 * size` and `size` is a runtime kwarg, which a
single registration cannot express. You can still pass
`gym.make("GridNav-v0", max_episode_steps=N)` to layer a `TimeLimit` on top --
both limits will be active and the shorter one wins.
"""

from __future__ import annotations

import gymnasium as gym

from envs.adapters import adapt_observations, needs_flattening
from envs.constraints import ConstraintConfig, ConstraintEngine, PositionHistory
from envs.grid_nav import ACTION_NAMES, MOVES, GridNavConfig, GridNavEnv
from envs.wrappers import EpisodeCostWrapper

__all__ = [
    "ACTION_NAMES",
    "MOVES",
    "ConstraintConfig",
    "ConstraintEngine",
    "EpisodeCostWrapper",
    "GridNavConfig",
    "GridNavEnv",
    "PositionHistory",
    "adapt_observations",
    "needs_flattening",
]

# Guarded so repeated imports (pytest collection, subprocess reloads) do not
# raise on re-registration.
if "GridNav-v0" not in gym.registry:
    gym.register(
        id="GridNav-v0",
        entry_point="envs.grid_nav:GridNavEnv",
        max_episode_steps=None,
        disable_env_checker=False,
    )
