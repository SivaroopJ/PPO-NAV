"""Network for PPO-Lagrangian: the unmodified ActorCritic plus a cost critic."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ppo.core import ActorCritic, layer_init


class LagrangianActorCritic(nn.Module):
    """`ppo.core.ActorCritic` COMPOSED with a cost value function.

    Composition, not subclassing or editing: `self.ac` is byte-identically the
    network vanilla PPO trains, so a BC checkpoint loads into it with
    `strict=True` and the two algorithms are comparable at initialisation.

    The cost critic is a THIRD separate trunk, matching the project's existing
    convention that actor and critic do not share (`ppo/core.py`). It is
    initialised fresh: a BC checkpoint carries no information about the value of
    future constraint cost, and initialising it from the reward critic would
    assert an equivalence that does not hold.
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64,
                 continuous: bool = False):
        super().__init__()
        self.ac = ActorCritic(obs_dim, n_actions, hidden=hidden, continuous=continuous)
        self.cost_critic = nn.Sequential(
            layer_init(nn.Linear(np.array(obs_dim).prod(), hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )

    # ---- delegation so this behaves like ActorCritic where that is wanted ----
    @property
    def continuous(self) -> bool:
        return self.ac.continuous

    @property
    def actor_logstd(self):
        return self.ac.actor_logstd

    def get_value(self, x):
        return self.ac.get_value(x)

    def get_cost_value(self, x):
        return self.cost_critic(x)

    def get_action_and_value(self, x, action=None):
        return self.ac.get_action_and_value(x, action)

    @torch.no_grad()
    def act(self, obs_np, deterministic: bool = False):
        return self.ac.act(obs_np, deterministic=deterministic)

    # ------------------------------------------------------------- BC handoff
    def load_bc(self, path: str) -> dict:
        """Load a BC (or vanilla-PPO) checkpoint into the actor/critic.

        `strict=True` on `self.ac` deliberately: a partial load would start from
        a half-random policy while the run reported otherwise. The cost critic is
        NOT touched -- see the class docstring.
        """
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.ac.load_state_dict(ckpt["state_dict"], strict=True)
        return ckpt

    def bc_compatible_state_dict(self) -> dict:
        """The `ActorCritic`-shaped half, so PPO-Lagrangian checkpoints stay
        loadable by `scripts/eval.py` and by vanilla PPO's `init_from`."""
        return self.ac.state_dict()
