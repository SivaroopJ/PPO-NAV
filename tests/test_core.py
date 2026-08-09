"""Specification for ppo/core.py. Red until you implement it.

    pytest tests/test_core.py -q
"""

import numpy as np
import pytest
import torch
from torch.distributions.categorical import Categorical

pytestmark = pytest.mark.needs_ppo

OBS_DIM, N_ACTIONS, BATCH = 50, 4, 7


@pytest.fixture
def agent():
    from ppo.core import ActorCritic

    torch.manual_seed(0)
    return ActorCritic(OBS_DIM, N_ACTIONS)


@pytest.fixture
def x():
    torch.manual_seed(1)
    return torch.randn(BATCH, OBS_DIM)


def test_get_value_shape(agent, x):
    assert agent.get_value(x).shape == (BATCH, 1)


def test_get_action_and_value_shapes(agent, x):
    action, logprob, entropy, value = agent.get_action_and_value(x)
    assert action.shape == (BATCH,)
    assert logprob.shape == (BATCH,)
    assert entropy.shape == (BATCH,)
    assert value.shape == (BATCH, 1)
    assert action.dtype in (torch.int64, torch.long)
    assert (action >= 0).all() and (action < N_ACTIONS).all()


def test_passed_action_is_returned_unchanged(agent, x):
    """The update path must EVALUATE the given actions, not resample them.
    Resampling makes ratio = exp(new_logp - old_logp) meaningless and nothing
    learns -- while everything still runs."""
    given = torch.tensor([0, 1, 2, 3, 0, 1, 2])
    returned, _, _, _ = agent.get_action_and_value(x, given)
    torch.testing.assert_close(returned, given)


def test_logprob_matches_categorical_over_actor_logits(agent, x):
    """Pins the distribution: Categorical over the actor's raw logits."""
    given = torch.tensor([0, 1, 2, 3, 0, 1, 2])
    _, logprob, entropy, _ = agent.get_action_and_value(x, given)
    logits = agent.actor(x)
    expected = Categorical(logits=logits)
    torch.testing.assert_close(logprob, expected.log_prob(given), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(entropy, expected.entropy(), rtol=1e-5, atol=1e-6)


def test_entropy_bounded_by_log_n_actions(agent, x):
    _, _, entropy, _ = agent.get_action_and_value(x)
    assert (entropy <= np.log(N_ACTIONS) + 1e-5).all()
    assert (entropy >= 0).all()


def test_initial_policy_is_near_uniform(agent, x):
    """Consequence of the std=0.01 policy-head gain: at init the policy must be
    almost uniform, or exploration is dead before it starts."""
    _, _, entropy, _ = agent.get_action_and_value(x)
    assert entropy.mean().item() > np.log(N_ACTIONS) - 0.05


def test_actor_and_critic_are_separate_trunks(agent):
    """No shared layers -- cleanrl's ppo.py builds two independent Sequentials."""
    actor_params = {id(p) for p in agent.actor.parameters()}
    critic_params = {id(p) for p in agent.critic.parameters()}
    assert actor_params.isdisjoint(critic_params)


def test_head_init_gains(agent):
    """Probe layer_init's gains. Loose bounds -- orthogonal init of a (1, 64)
    or (4, 64) matrix has real sampling spread."""
    actor_head = [m for m in agent.actor if isinstance(m, torch.nn.Linear)][-1]
    critic_head = [m for m in agent.critic if isinstance(m, torch.nn.Linear)][-1]
    assert actor_head.out_features == N_ACTIONS
    assert critic_head.out_features == 1
    assert actor_head.weight.std().item() < 0.05, "policy head should use std=0.01"
    assert critic_head.weight.std().item() > 0.02, "value head should use std=1.0"
    torch.testing.assert_close(actor_head.bias, torch.zeros_like(actor_head.bias))


def test_hidden_activation_is_tanh(agent):
    assert any(isinstance(m, torch.nn.Tanh) for m in agent.actor)
    assert any(isinstance(m, torch.nn.Tanh) for m in agent.critic)
    for module in (agent.actor, agent.critic):
        for m in module:
            assert not isinstance(
                m, (torch.nn.Dropout, torch.nn.BatchNorm1d, torch.nn.LayerNorm)
            ), "no dropout/batchnorm/layernorm -- they break the on-policy assumption"


def test_deterministic_under_seed(agent, x):
    torch.manual_seed(42)
    a1, lp1, _, v1 = agent.get_action_and_value(x)
    torch.manual_seed(42)
    a2, lp2, _, v2 = agent.get_action_and_value(x)
    torch.testing.assert_close(a1, a2)
    torch.testing.assert_close(lp1, lp2)
    torch.testing.assert_close(v1, v2)


def test_act_helper(agent):
    obs = np.random.default_rng(0).normal(size=(3, OBS_DIM)).astype(np.float32)
    sampled = agent.act(obs)
    assert sampled.shape == (3,)
    assert ((sampled >= 0) & (sampled < N_ACTIONS)).all()

    greedy = agent.act(obs, deterministic=True)
    np.testing.assert_array_equal(greedy, agent.act(obs, deterministic=True))
    expected = agent.actor(torch.as_tensor(obs)).argmax(-1).numpy()
    np.testing.assert_array_equal(greedy, expected)


def test_act_accepts_a_single_observation(agent):
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    out = agent.act(obs, deterministic=True)
    assert np.asarray(out).size == 1


# -------------------------------------------------------- explained_variance


def test_explained_variance_perfect_prediction():
    from ppo.core import explained_variance

    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert explained_variance(y, y) == pytest.approx(1.0)


def test_explained_variance_mean_predictor_is_zero():
    from ppo.core import explained_variance

    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert explained_variance(np.full_like(y, y.mean()), y) == pytest.approx(0.0)


def test_explained_variance_can_go_negative():
    from ppo.core import explained_variance

    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert explained_variance(-y, y) < 0.0


def test_explained_variance_nan_on_constant_target():
    from ppo.core import explained_variance

    y = np.ones(5)
    assert np.isnan(explained_variance(np.zeros(5), y))
