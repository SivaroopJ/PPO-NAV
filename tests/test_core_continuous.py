"""Spec for the Gaussian policy head.

The discrete path was mutation-tested (see README); this file holds the same
discipline for continuous actions. Each test below fails against a specific,
plausible mistake:

  * dropping `.sum(1)` on log_prob / entropy
  * clipping the action before storing it
  * resampling in the update instead of re-evaluating
  * treating `deterministic` as an argmax rather than the mean
  * leaving the buffer's action dtype at torch.long

All of them are silent: the agent still trains, just on the wrong objective.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ppo.buffer import RolloutBuffer
from ppo.core import ActorCritic

pytestmark = pytest.mark.needs_ppo

OBS, ACT, B = 8, 2, 16


@pytest.fixture
def agent():
    torch.manual_seed(0)
    return ActorCritic(OBS, ACT, continuous=True)


def test_shapes(agent):
    x = torch.randn(B, OBS)
    action, logp, ent, value = agent.get_action_and_value(x)
    assert action.shape == (B, ACT), "one action per dimension"
    assert logp.shape == (B,), "log_prob must be SUMMED over action dims"
    assert ent.shape == (B,), "entropy must be SUMMED over action dims"
    assert value.shape == (B, 1)
    assert action.dtype == torch.float32


def test_logprob_is_the_sum_over_dimensions_not_the_mean(agent):
    """`.mean(1)` has the same shape as `.sum(1)` and is wrong by a factor of
    act_dim. Shape checks alone cannot catch it, so check the value."""
    from torch.distributions.normal import Normal

    x = torch.randn(B, OBS)
    action, logp, ent, _ = agent.get_action_and_value(x)

    mean = agent.actor(x)
    std = agent.actor_logstd.expand_as(mean).exp()
    per_dim = Normal(mean, std).log_prob(action)
    assert per_dim.shape == (B, ACT)
    assert torch.allclose(logp, per_dim.sum(1), atol=1e-6)
    assert not torch.allclose(logp, per_dim.mean(1), atol=1e-6)
    assert torch.allclose(ent, Normal(mean, std).entropy().sum(1), atol=1e-6)


def test_actor_logstd_is_a_learnable_leaf_that_gets_gradient(agent):
    """State-INDEPENDENT std: one parameter per action dim, not a network head.
    If it were a buffer or a constant, exploration could never adapt."""
    assert isinstance(agent.actor_logstd, torch.nn.Parameter)
    assert agent.actor_logstd.shape == (1, ACT)
    assert agent.actor_logstd.requires_grad
    assert torch.allclose(agent.actor_logstd, torch.zeros(1, ACT)), "init std must be 1.0"
    assert any(p is agent.actor_logstd for p in agent.parameters())

    _, logp, _, _ = agent.get_action_and_value(torch.randn(B, OBS))
    logp.sum().backward()
    assert agent.actor_logstd.grad is not None
    assert torch.isfinite(agent.actor_logstd.grad).all()
    assert (agent.actor_logstd.grad != 0).any()


def test_supplied_actions_are_reevaluated_not_resampled(agent):
    """The heart of PPO. Passing an action back must give ITS log-prob under the
    current parameters -- deterministically, and identically across calls."""
    x = torch.randn(B, OBS)
    action, logp, _, _ = agent.get_action_and_value(x)

    a2, logp2, _, _ = agent.get_action_and_value(x, action)
    assert torch.equal(a2, action), "the supplied action must be returned unchanged"
    assert torch.allclose(logp2, logp, atol=1e-6)

    a3, logp3, _, _ = agent.get_action_and_value(x, action)
    assert torch.allclose(logp3, logp2, atol=1e-7), "re-evaluation must be deterministic"


def test_actions_are_not_clipped_before_being_returned(agent):
    """The env clips; we must not. A stored clipped action with an unclipped
    log_prob makes the ratio exp(new - old) meaningless."""
    torch.manual_seed(1)
    # std=1 around a near-zero mean: |a| > 1 happens on ~32% of samples.
    x = torch.randn(4096, OBS)
    action, _, _, _ = agent.get_action_and_value(x)
    assert action.abs().max() > 1.0, "no sample outside [-1, 1] -- is something clipping?"


def test_deterministic_act_returns_the_mean(agent):
    obs = np.random.randn(B, OBS).astype(np.float32)
    a = agent.act(obs, deterministic=True)
    assert a.shape == (B, ACT)
    with torch.no_grad():
        expected = agent.actor(torch.as_tensor(obs)).numpy()
    assert np.allclose(a, expected, atol=1e-6)
    # ...and twice in a row, unlike sampling.
    assert np.allclose(a, agent.act(obs, deterministic=True), atol=1e-7)


def test_stochastic_act_differs_from_the_mean(agent):
    obs = np.random.randn(B, OBS).astype(np.float32)
    assert not np.allclose(
        agent.act(obs, deterministic=False), agent.act(obs, deterministic=True), atol=1e-3
    )


def test_discrete_path_is_untouched():
    """The GridNav results must remain reproducible from this same class."""
    torch.manual_seed(0)
    disc = ActorCritic(OBS, 4)
    assert disc.continuous is False
    assert not hasattr(disc, "actor_logstd")
    action, logp, ent, value = disc.get_action_and_value(torch.randn(B, OBS))
    assert action.shape == (B,) and action.dtype == torch.int64
    assert logp.shape == (B,) and ent.shape == (B,) and value.shape == (B, 1)


def test_buffer_stores_continuous_actions_without_truncating_them():
    """The default dtype is torch.long, which would silently floor 0.37 to 0."""
    buf = RolloutBuffer(4, 2, (OBS,), (ACT,), torch.device("cpu"), action_dtype=torch.float32)
    assert buf.actions.dtype == torch.float32

    action = torch.tensor([[0.37, -0.82], [1.5, -1.5]])
    buf.add(
        0,
        obs=torch.zeros(2, OBS),
        action=action,
        logprob=torch.zeros(2),
        reward=torch.zeros(2),
        done=torch.zeros(2),
        value=torch.zeros(2),
    )
    assert torch.allclose(buf.actions[0], action)


def test_buffer_default_dtype_is_still_long_for_discrete():
    buf = RolloutBuffer(4, 2, (OBS,), (), torch.device("cpu"))
    assert buf.actions.dtype == torch.long


@pytest.mark.parametrize("act_dim", [1, 2])
def test_minibatches_keep_the_action_dimension(act_dim):
    """Regression: `actions.reshape(-1)` flattened act_dim away.

    On act_dim=1 the element count is unchanged, so nothing errors -- the
    trailing 1 is simply dropped, log_prob broadcasts (B, 1) against (B,) to
    (B, B), and .sum(1) returns a finite (B,) tensor. Training runs, the critic
    even fits, and the only symptom is approx_kl ~90 with clipfrac pinned at 1.0.
    On act_dim>1 it is worse: mb_inds then index ACROSS timesteps, pairing every
    action with another step's log-prob.
    """
    T, N = 8, 4
    buf = RolloutBuffer(
        T, N, (OBS,), (act_dim,), torch.device("cpu"), action_dtype=torch.float32
    )
    buf.actions.copy_(torch.arange(T * N * act_dim, dtype=torch.float32).reshape(T, N, act_dim))
    rng = np.random.default_rng(0)

    seen = []
    for mb in buf.minibatches(4, rng):
        assert mb["actions"].shape == (T * N // 4, act_dim)
        assert mb["logprobs"].shape == (T * N // 4,)
        seen.append(mb["actions"])

    # Every stored action vector must survive intact, as a unit.
    flat = torch.cat(seen).sort(dim=0).values
    expected = buf.actions.reshape(-1, act_dim).sort(dim=0).values
    assert torch.equal(flat, expected)


def test_ratio_is_exactly_one_on_the_first_reevaluation(agent):
    """The end-to-end consequence of the bug above, stated as PPO requires it.

    Before any gradient step, exp(new_logp - old_logp) must be 1 for every
    sample. Anything else means the stored action and the stored log-prob do not
    describe the same event.
    """
    T, N = 8, 4
    buf = RolloutBuffer(T, N, (OBS,), (ACT,), torch.device("cpu"), action_dtype=torch.float32)
    for step in range(T):
        obs = torch.randn(N, OBS)
        with torch.no_grad():
            action, logprob, _, value = agent.get_action_and_value(obs)
        buf.add(
            step,
            obs=obs,
            action=action,
            logprob=logprob,
            reward=torch.zeros(N),
            done=torch.zeros(N),
            value=value.flatten(),
        )

    for mb in buf.minibatches(2, np.random.default_rng(0)):
        with torch.no_grad():
            _, newlogprob, _, _ = agent.get_action_and_value(mb["obs"], mb["actions"])
        ratio = (newlogprob - mb["logprobs"]).exp()
        assert ratio.shape == mb["logprobs"].shape
        assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-5)
