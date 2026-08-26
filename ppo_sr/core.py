"""The anti-goal-conditioned critic, built AROUND an unmodified `ppo.core.ActorCritic`.

Trott et al. section 3, last paragraph: "we include the state s_t, episode goal g, and
anti-goal gbar as inputs to the critic network V; the policy pi sees only s_t and g."
That is the one place where Sibling Rivalry touches the network rather than the reward,
and it is not optional -- a critic that cannot see gbar is asked to predict a return that
depends on a quantity hidden from it, so its residual is irreducible and the advantages
are correspondingly noisy.

PPO_SR.md section 3 forbids changing the critic architecture. Both constraints are met by
COMPOSITION, the pattern `ppo_lag/core.py` already established here: `ppo.core.ActorCritic`
is instantiated unmodified and used for acting, and the anti-goal critic is a SEPARATE
trunk of identical width, depth, activation and initialisation gains, differing only in
that its input is two dimensions wider. Nothing under `ppo/` is edited, subclassed or
monkey-patched.

THE INITIALISATION-ORDER TRAP
-----------------------------
`ppo/core.py` builds `self.critic` BEFORE `self.actor`, and both draw from the global
torch RNG through `layer_init`'s orthogonal initialisation. So the actor's initial weights
depend on how many random numbers the critic consumed. If the SR arm built a wider critic
first, its ACTOR would start from different weights than the baseline arms' at the same
seed -- and the four arms would then differ at initialisation by something other than the
reward, quietly violating PPO_SR.md section 7.

Hence: `self.ac` is constructed FIRST, with arguments that do not depend on
`use_anti_goal`, and the SR critic afterwards. Pinned by
`tests/test_ppo_sr.py::test_actor_init_is_identical_with_and_without_the_anti_goal`.

Following this repo's convention (`Args.count_bonus`, `CurriculumConfig.enabled`,
`ContinuousConstraintWrapper`), "off" means the module is NEVER CONSTRUCTED: the baseline
arms get no SR critic at all rather than an SR critic fed zeros. Feeding zeros would not
be equivalent -- an orthogonal draw on a (64, obs+2) matrix is not the (64, obs) draw with
two zero columns appended, so the observation-half weights would differ too.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ppo.core import ActorCritic, layer_init

#: Slice of the flattened PointMaze observation holding `desired_goal`. gymnasium's
#: `flatten` walks a Dict space in SORTED KEY ORDER, so the layout is
#: `achieved_goal(2) | desired_goal(2) | observation(4) | ...`. The anti-goal is a point
#: in the same space as the goal, so it must be normalised with the goal's statistics --
#: assuming the intuitive `[x, y, vx, vy, gx, gy]` instead is the trap `envs/planner.py`
#: documents at length.
GOAL_SLICE = slice(2, 4)


def normalize_anti_goal(gbar_raw, obs_rms: dict | None):
    """Put a raw world-frame anti-goal on the same scale as the critic's other inputs.

    `obs_rms` is `ppo.utils.obs_rms_state(envs)` -- `None` when `normalize_obs` is off,
    in which case this is the identity. The +-10 clip and the 1e-8 epsilon mirror
    `ppo/utils.py`'s `NormalizeObservation` + `TransformObservation` pair exactly, so the
    anti-goal channel and the goal channel are the same units.
    """
    import numpy as _np

    gbar = _np.asarray(gbar_raw, dtype=_np.float64).reshape(-1, 2)
    if obs_rms is None:
        return gbar.astype(_np.float32)
    mean = _np.asarray(obs_rms["mean"])[GOAL_SLICE]
    var = _np.asarray(obs_rms["var"])[GOAL_SLICE]
    return _np.clip((gbar - mean) / _np.sqrt(var + 1e-8), -10.0, 10.0).astype(_np.float32)


class SRActorCritic(nn.Module):
    """`ppo.core.ActorCritic` plus, optionally, a `V(s, g, gbar)` critic.

    `use_anti_goal=False` reproduces vanilla PPO exactly: every call delegates to the
    composed `ActorCritic`, and no extra parameter exists.
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden: int = 64,
        continuous: bool = False,
        use_anti_goal: bool = False,
        anti_goal_dim: int = 2,
    ) -> None:
        super().__init__()
        # FIRST, and with arguments independent of `use_anti_goal` -- see the module
        # docstring. Do not reorder.
        self.ac = ActorCritic(obs_dim, n_actions, hidden=hidden, continuous=continuous)
        self.continuous = continuous
        self.use_anti_goal = bool(use_anti_goal)
        self.anti_goal_dim = int(anti_goal_dim)

        if self.use_anti_goal:
            # Identical to ppo/core.py's critic in width, depth, activation and gains
            # (sqrt(2) on hidden layers, 1.0 on the value head). Only the input width
            # changes, which is the whole content of the paper's V(s, g, gbar).
            self.sr_critic = nn.Sequential(
                layer_init(nn.Linear(int(obs_dim) + self.anti_goal_dim, hidden)),
                nn.Tanh(),
                layer_init(nn.Linear(hidden, hidden)),
                nn.Tanh(),
                layer_init(nn.Linear(hidden, 1), std=1.0),
            )

    # ----------------------------------------------------------------- delegation
    @property
    def actor(self) -> nn.Module:
        return self.ac.actor

    @property
    def actor_logstd(self) -> nn.Parameter:
        return self.ac.actor_logstd

    def get_value(self, x: torch.Tensor, gbar: torch.Tensor | None = None) -> torch.Tensor:
        """(B, obs_dim) [, (B, 2)] -> (B, 1)."""
        if not self.use_anti_goal:
            return self.ac.get_value(x)
        if gbar is None:
            raise ValueError("use_anti_goal=True but no anti-goal was supplied to get_value")
        return self.sr_critic(torch.cat([x, gbar], dim=-1))

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: torch.Tensor | None = None,
        gbar: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """As `ppo.core.ActorCritic.get_action_and_value`, but the value is V(s, g, gbar).

        The policy branch is untouched: the anti-goal is NOT an actor input, which is why
        relabeling an episode after the fact cannot change a single stored log-probability
        and the PPO ratio invariant survives SR unchanged.

        Accepted inefficiency: `ActorCritic.get_action_and_value` computes its own
        `self.critic(x)` unconditionally and we discard it. That tensor never reaches the
        loss, so `self.ac.critic` receives no gradient and stays frozen at its orthogonal
        initialisation -- see `eval_compatible_state_dict`. Avoiding the waste would mean
        duplicating the Normal/Categorical construction from `ppo/core.py`, which is
        exactly the drift this package exists to prevent, and GPU_NOTES.md measures all
        tensor math at ~9% of wall clock.
        """
        act, logp, entropy, value = self.ac.get_action_and_value(x, action)
        if not self.use_anti_goal:
            return act, logp, entropy, value
        return act, logp, entropy, self.get_value(x, gbar)

    def rollout_action(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample an action and its log-probability, WITHOUT a value estimate.

        The anti-goal is the sibling's terminal state, which does not exist until both
        siblings have finished, so V(s, g, gbar) cannot be computed during the rollout.
        Values are filled in by a second no-grad pass at relabel time -- still on-policy,
        because no optimiser step happens in between, so that pass uses exactly the
        parameters that were current during collection.

        The log-probability is unaffected by any of this: the actor never sees gbar, so
        relabeling cannot change a single stored log-prob and PPO's ratio invariant
        (`exp(new_logp - old_logp) == 1` before the first gradient step) survives SR
        untouched.
        """
        act, logp, _entropy, _value = self.ac.get_action_and_value(x)
        return act, logp

    @torch.no_grad()
    def act(self, obs_np: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Actor-only inference. Identical to vanilla PPO on every arm."""
        return self.ac.act(obs_np, deterministic=deterministic)

    # ------------------------------------------------------------------ BC handoff
    def load_bc(self, path: str) -> dict:
        """Load a BC (or vanilla-PPO) checkpoint into the composed `ActorCritic`.

        The pattern is `ppo_lag/core.py::load_bc` verbatim, and it is the ONLY thing
        Sibling Rivalry needs in order to start from a demonstration-trained policy:
        the actor is `self.ac.actor`, so a checkpoint written by `bc/train.py` -- which
        trains an unmodified `ppo.core.ActorCritic` precisely so this stays a state_dict
        load -- drops straight in.

        `strict=True` on `self.ac`, deliberately. A non-strict load would silently
        accept a partial match and the run would report "initialised from BC" while
        starting from a half-random policy. It is also what makes cross-observation
        loading impossible: a Track A checkpoint has an 8-input first layer and an
        obstacle-aware actor does not, so the shapes disagree and this RAISES instead
        of quietly reinterpreting one experiment's weights as another's.

        `sr_critic` is NOT touched and stays at its orthogonal initialisation. That is
        not an oversight, it is forced: under `use_anti_goal` the trained critic takes
        `obs_dim + 2` inputs (state, goal, ANTI-goal) and no BC checkpoint contains such
        a thing -- the anti-goal does not exist until two siblings have finished, which
        is a property of the rollout, not of the demonstration set. So the SR arm gets
        an ACTOR-ONLY handoff while `bc/train.py --fit-value` could give the plain-PPO
        arm a pretrained critic too. That asymmetry is a real confound between the two
        arms and is reported rather than absorbed; both arms use actor-only init in the
        headline comparison so it cancels.
        """
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.ac.load_state_dict(ckpt["state_dict"], strict=True)
        return ckpt

    # ---------------------------------------------------------------- checkpointing
    def eval_compatible_state_dict(self) -> dict:
        """An `ActorCritic`-shaped state dict, so `scripts/eval.py` can load it unchanged.

        WARNING, and the reason the checkpoint also records `critic_is_stale`: when
        `use_anti_goal=True` the `ActorCritic` half's CRITIC is never trained. Its output
        is discarded in `get_action_and_value`, so it carries no gradient and Adam never
        touches it. `scripts/eval.py` only ever calls `act()`, which is actor-only, so
        this is harmless there -- but do not read a value estimate out of an SR checkpoint.
        The trained critic is `sr_critic`, saved under its own key.
        """
        return self.ac.state_dict()

    def critic_is_stale(self) -> bool:
        return self.use_anti_goal
