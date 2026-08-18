"""Networks and pure-math helpers.  >>> YOU IMPLEMENT THIS FILE <<<

Reference: ~/projects/cleanrl/cleanrl/ppo.py @ fe8d8a0
A working, gymnasium-1.3-patched copy is at reference/ppo_cleanrl_ref.py.
Line numbers below refer to the PRISTINE upstream file.

DELIBERATE DIVERGENCES FROM CLEANRL (do not "fix" these to match):
  1. AutoresetMode.SAME_STEP is passed to SyncVectorEnv (ppo/utils.py).
  2. Truncation IS bootstrapped; cleanrl treats truncation as termination.
  3. Episode logging reads the vector wrapper's infos["episode"].

This module deliberately has NO dependency on gymnasium and none on the config,
so tests/test_core.py can exercise it in isolation.

Order of work: core.py -> buffer.py -> train.py, driven by
    pytest tests/test_gae.py tests/test_core.py
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical
from torch.distributions.normal import Normal


def layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    """Orthogonal initialisation. cleanrl ppo.py:94-97.

    GIVEN — do not reimplement. It is three lines, copying it teaches nothing,
    and getting the gains wrong is a silent killer rather than a crash.

    This is detail #2 of "The 37 Implementation Details of PPO": orthogonal
    init with gain sqrt(2) on hidden layers, 0.01 on the policy head (so the
    initial policy is near-uniform and exploration does not collapse), and 1.0
    on the value head.
    """
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    """Separate (non-shared) MLP trunks for policy and value. cleanrl ppo.py:100-126.

    Architecture, per PLAN.md:
        obs_dim -> 64 -> Tanh -> 64 -> Tanh -> head

        critic head: nn.Linear(64, 1)          layer_init(std=1.0)    ppo.py:108
        actor  head: nn.Linear(64, n_actions)  layer_init(std=0.01)   ppo.py:115

    Do NOT share the trunk between actor and critic. Do NOT add dropout,
    batchnorm or layernorm — all three interact badly with the on-policy
    assumption and none appear in the reference.

    Tanh, not ReLU: it is what cleanrl, SB3 and the PPO paper all use for
    continuous-state control, and it keeps activations bounded, which matters
    because there is no observation normalisation here.
    """

    def __init__(
        self, obs_dim: int, n_actions: int, hidden: int = 64, continuous: bool = False
    ) -> None:
        super().__init__()
        #raise NotImplementedError(
        #    "core.py step 1: build self.critic and self.actor. See cleanrl ppo.py:100-116."
        #)
        # CONTINUOUS BRANCH. Reference is cleanrl ppo_continuous_action.py, not
        # ppo.py. The trunk, the widths and the init gains are IDENTICAL -- the
        # only differences are what the head means and how a distribution is
        # built from it:
        #   discrete:   head -> n_actions logits  -> Categorical
        #   continuous: head -> n_actions MEANS   -> Normal(mean, logstd.exp())
        # 64x64 tanh is the standard width for continuous control (cleanrl uses
        # it for the whole MuJoCo suite, SB3's MlpPolicy defaults to it), so
        # nothing here needs to grow for PointMaze.
        self.continuous = continuous
        if continuous:
            # STATE-INDEPENDENT log std, one per action dimension, shared across
            # states. A std predicted per-state is a well-known route to entropy
            # collapse. Stored as a log so the parameter is unconstrained while
            # the std it implies stays positive. zeros -> std 1.0 at init.
            self.actor_logstd = nn.Parameter(torch.zeros(1, n_actions))

        self.critic = nn.Sequential(
            layer_init(nn.Linear(np.array(obs_dim).prod(),hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden,hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden,1), std=1.0),
        )

        self.actor = nn.Sequential(
            layer_init(nn.Linear(np.array(obs_dim).prod(),hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden,hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, n_actions), std=0.01),
        )


    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        """(B, obs_dim) -> (B, 1). cleanrl ppo.py:118-119."""
        #raise NotImplementedError("core.py step 2: see cleanrl ppo.py:118-119")
        return self.critic(x)

    def get_action_and_value(
        self, x: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """cleanrl ppo.py:121-126.

        Returns (action, log_prob, entropy, value) with shapes
            (B,), (B,), (B,), (B, 1)

        Called two different ways, and the distinction is the heart of PPO:

            rollout:  action=None      -> SAMPLE from Categorical(logits=...)
            update:   action supplied  -> re-evaluate log_prob and entropy of
                                          those SAME actions under the CURRENT
                                          parameters.

        The second path is what makes ratio = exp(new_logp - old_logp) mean
        "how much more likely is this action now than when it was collected".
        If you resample in the update, the ratio is noise and nothing learns.

        Use Categorical(logits=...), not Categorical(probs=softmax(...)) — the
        logits path is numerically stabler.

        CONTINUOUS: shapes become (B, act_dim) for the action, (B,) for log_prob
        and entropy. Both are SUMMED over the action dimensions, because the
        dimensions are modelled as independent and the joint log-probability of
        independent variables is the sum of the marginals. Forgetting the sum
        leaves a (B, act_dim) log_prob that broadcasts silently against the
        (B,) advantages and quietly optimises the wrong objective.
        """
        #raise NotImplementedError("core.py step 3: see cleanrl ppo.py:121-126")
        if self.continuous:
            mean = self.actor(x)
            std = self.actor_logstd.expand_as(mean).exp()
            probs = Normal(mean, std)
            if action is None:
                action = probs.sample()
            # NOTE: the action is deliberately NOT clipped here. The env clips it
            # (PointMaze does so in point.py). Storing a clipped action would make
            # the stored log_prob inconsistent with the stored action, and the
            # ratio exp(new - old) meaningless -- the continuous analogue of
            # resampling in the update.
            return (
                action,
                probs.log_prob(action).sum(1),
                probs.entropy().sum(1),
                self.critic(x),
            )

        logits = self.actor(x)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)

    @torch.no_grad()
    def act(self, obs_np: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Inference helper for scripts/eval.py and scripts/record.py.

        NOT in cleanrl — this one is yours. Accepts a numpy observation of shape
        (obs_dim,) or (B, obs_dim) and returns numpy actions.

        deterministic=True -> argmax over logits instead of sampling. Use it for
        evaluation and for recording video; a sampled policy looks drunk on
        video even when it is good.

        CONTINUOUS: deterministic means the MEAN of the Gaussian, which is its
        mode. There is no argmax to take.
        """
        #raise NotImplementedError("core.py step 4: no cleanrl equivalent")
        x = torch.as_tensor(obs_np, dtype=torch.float32, device=next(self.parameters()).device)

        if self.continuous:
            mean = self.actor(x)
            if deterministic:
                action = mean
            else:
                # reshape(-1), not expand_as(mean). `actor_logstd` is (1, act_dim)
                # so that it broadcasts over a BATCH inside get_action_and_value,
                # but `act` is also called with a SINGLE unbatched observation --
                # which is exactly what scripts/eval.py does. `expand_as` then
                # raised on mean of shape (act_dim,), because expand cannot
                # reduce a (1, act_dim) tensor to one dimension. Flattening to
                # (act_dim,) lets Normal broadcast correctly against both a
                # (act_dim,) mean and a (batch, act_dim) one.
                std = self.actor_logstd.reshape(-1).exp()
                action = Normal(mean, std).sample()
            return action.cpu().numpy()

        logits = self.actor(x)

        if deterministic:
            action = torch.argmax(logits, dim=-1)
        else:
            action = Categorical(logits=logits).sample()

        return action.cpu().numpy()


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """1 - Var(y_true - y_pred) / Var(y_true). cleanrl ppo.py:295-297.

    Return float("nan") when Var(y_true) == 0.

    This is the single most useful diagnostic in PLAN.md's checklist. It answers
    "is my critic doing anything at all":
        ~1.0  the critic explains the returns  (healthy, climbs over training)
        ~0.0  the critic is no better than predicting the mean
        < 0   the critic is worse than useless -> your advantages are noise,
              and the bug is almost always in GAE or the returns computation.
    """
    var_y = np.var(y_true)

    if var_y == 0:
        return float("nan")
    
    return float(1.0 - np.var(y_true - y_pred)/var_y)
    