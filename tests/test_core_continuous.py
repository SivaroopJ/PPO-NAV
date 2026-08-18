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


# ------------------------------------------------ shared observation statistics


def _norm_args(**kw):
    from ppo.config import Args

    base = dict(
        env_id="Pendulum-v1", exp_name="test", num_envs=4, num_steps=8,
        total_timesteps=32, torch_threads=1, save_model=False, normalize_obs=True,
    )
    base.update(kw)
    return Args(**base).finalize()


def test_all_sub_envs_share_one_running_mean():
    """gymnasium's NormalizeObservation is PER-ENV, so N envs would otherwise
    each normalise using statistics from 1/N of the data. SB3's VecNormalize
    keeps one shared estimate; this makes ours match."""
    from ppo.utils import _normalize_obs_wrappers, make_vector_env

    envs = make_vector_env(_norm_args(), "test")
    wrappers = _normalize_obs_wrappers(envs)
    assert len(wrappers) == 4
    assert all(w.obs_rms is wrappers[0].obs_rms for w in wrappers), "statistics not shared"
    envs.close()


def test_shared_statistics_accumulate_every_sub_envs_samples():
    """The count must grow by num_envs per vector step, not by 1."""
    from ppo.utils import _normalize_obs_wrappers, make_vector_env

    envs = make_vector_env(_norm_args(), "test")
    rms = _normalize_obs_wrappers(envs)[0].obs_rms
    envs.reset(seed=0)
    before = rms.count
    steps = 10
    for _ in range(steps):
        envs.step(np.stack([envs.single_action_space.sample() for _ in range(4)]))
    # 4 envs x 10 steps of observations land in ONE estimate.
    assert rms.count - before == pytest.approx(4 * steps, abs=1e-6)
    envs.close()


def test_unshared_statistics_would_diverge_between_envs():
    """Positive control: without sharing, the per-env estimates really do differ,
    so the test above is not vacuous."""
    from ppo.utils import _normalize_obs_wrappers, make_vector_env

    envs = make_vector_env(_norm_args(), "test")
    wrappers = _normalize_obs_wrappers(envs)
    from gymnasium.wrappers.utils import RunningMeanStd

    for w in wrappers:  # undo the sharing
        w.obs_rms = RunningMeanStd(shape=w.observation_space.shape, dtype=np.float64)
    envs.reset(seed=0)
    for _ in range(20):
        envs.step(np.stack([envs.single_action_space.sample() for _ in range(4)]))
    means = [w.obs_rms.mean for w in wrappers]
    assert not all(np.allclose(m, means[0]) for m in means[1:]), "envs saw identical data?"
    envs.close()


def test_checkpoint_stores_a_single_shared_estimate():
    from ppo.utils import make_vector_env, obs_rms_state

    envs = make_vector_env(_norm_args(), "test")
    envs.reset(seed=0)
    for _ in range(5):
        envs.step(np.stack([envs.single_action_space.sample() for _ in range(4)]))
    state = obs_rms_state(envs)
    assert isinstance(state, dict), "one shared estimate, not one per env"
    assert set(state) == {"mean", "var", "count"}
    # 4 envs x (1 reset observation + 5 steps), plus RunningMeanStd's 1e-4
    # initial pseudo-count. Unshared, this would read 6 rather than 24.
    assert state["count"] == pytest.approx(4 * 6 + 1e-4, abs=1e-3)
    envs.close()


def test_obs_rms_state_is_none_when_normalisation_is_off():
    from ppo.utils import make_vector_env, obs_rms_state

    envs = make_vector_env(_norm_args(normalize_obs=False), "test")
    assert obs_rms_state(envs) is None
    envs.close()


def test_eval_reads_both_the_new_dict_and_the_old_list_form():
    """Checkpoints written before sharing stored a list, one entry per sub-env."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval import _checkpoint_obs_rms

    entry = {"mean": np.zeros(3), "var": np.ones(3), "count": 10.0}
    assert _checkpoint_obs_rms({"obs_rms": entry}) is entry
    assert _checkpoint_obs_rms({"obs_rms": [entry, "second"]}) is entry
    assert _checkpoint_obs_rms({"obs_rms": None}) is None
    assert _checkpoint_obs_rms({}) is None


# --------------------------------------------------------------------------
# Regression: `act` on a SINGLE unbatched observation.
#
# Every act() test above passes a (B, OBS) batch, which is why this went
# unnoticed until Stage 1's sampling evaluation crashed on it:
#
#   RuntimeError: expand(torch.FloatTensor{[1, 2]}, size=[2])
#
# `actor_logstd` is (1, act_dim) so it broadcasts over a batch inside
# get_action_and_value. `scripts/eval.py`, `scripts/record.py` and
# `scripts/dump_rollout.py` all call act() with ONE observation, where mean is
# (act_dim,) and `expand_as` cannot reduce (1, act_dim) to one dimension.
#
# Only the sampling branch was affected -- deterministic returns the mean
# directly -- and training never calls act() at all, so no measured result moved.
# --------------------------------------------------------------------------
def test_act_accepts_a_single_unbatched_observation(agent):
    obs = np.random.randn(OBS).astype(np.float32)
    greedy = agent.act(obs, deterministic=True)
    assert greedy.shape == (ACT,)
    sampled = agent.act(obs, deterministic=False)
    assert sampled.shape == (ACT,)
    assert not np.allclose(sampled, greedy, atol=1e-4)


def test_unbatched_and_batched_act_agree_on_the_mean(agent):
    """The two call shapes must describe the same policy, not merely both run."""
    obs = np.random.randn(OBS).astype(np.float32)
    single = agent.act(obs, deterministic=True)
    batched = agent.act(obs[None, :], deterministic=True)
    assert np.allclose(single, batched[0], atol=1e-7)


def test_unbatched_sampling_uses_the_learnt_std(agent):
    """A silently-wrong std would still return the right SHAPE. Pin the scale:
    with actor_logstd forced to log(0.5), the sample spread must match it."""
    with torch.no_grad():
        agent.actor_logstd.fill_(float(np.log(0.5)))
    torch.manual_seed(0)
    obs = np.random.randn(OBS).astype(np.float32)
    mean = agent.act(obs, deterministic=True)
    draws = np.stack([agent.act(obs, deterministic=False) for _ in range(4000)])
    assert np.allclose(draws.mean(axis=0), mean, atol=0.05)
    assert np.allclose(draws.std(axis=0), 0.5, rtol=0.1)


def test_discrete_act_also_accepts_one_observation():
    """The GridNav path takes the same call shape and must keep working."""
    torch.manual_seed(0)
    disc = ActorCritic(OBS, 4)
    obs = np.random.randn(OBS).astype(np.float32)
    assert int(disc.act(obs, deterministic=True)) in range(4)
    assert int(disc.act(obs, deterministic=False)) in range(4)
