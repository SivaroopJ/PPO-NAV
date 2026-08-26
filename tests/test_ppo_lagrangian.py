"""Specification for PPO-Lagrangian (Architecture B).

The load-bearing property is SEPARATION: vanilla PPO in `ppo/` must remain an
untouched, reproducible baseline, and task reward must never be contaminated by
constraint cost. Both are asserted here rather than assumed.
"""

from __future__ import annotations

import pathlib
import numpy as np
import pytest
import torch

from ppo.core import ActorCritic
from ppo_lag.config import LagArgs
from ppo_lag.core import LagrangianActorCritic

OBS, ACT = 11, 2


# ------------------------------------------------------- separation from PPO
def test_ppo_lag_does_not_import_or_shadow_ppo_train():
    """PPO-Lagrangian is a separate ALGORITHM. If it ever imports vanilla PPO's
    training loop, a change to one silently changes the other."""
    import ppo_lag.train as lt

    src = open(lt.__file__).read()
    assert "from ppo.train" not in src and "import ppo.train" not in src


def test_lagrangian_network_contains_an_unmodified_actorcritic():
    m = LagrangianActorCritic(OBS, ACT, continuous=True)
    ref = ActorCritic(OBS, ACT, continuous=True)
    assert set(m.bc_compatible_state_dict()) == set(ref.state_dict()), (
        "the ActorCritic half must stay key-identical, or BC checkpoints and "
        "scripts/eval.py stop working"
    )
    for k, v in ref.state_dict().items():
        assert m.bc_compatible_state_dict()[k].shape == v.shape


# ------------------------------------------------------------- cost critic
def test_cost_critic_is_a_separate_network_from_the_task_critic():
    m = LagrangianActorCritic(OBS, ACT, continuous=True)
    task_ids = {id(p) for p in m.ac.critic.parameters()}
    cost_ids = {id(p) for p in m.cost_critic.parameters()}
    assert task_ids.isdisjoint(cost_ids)
    x = torch.randn(8, OBS)
    assert m.get_cost_value(x).shape == (8, 1)
    assert not torch.allclose(m.get_value(x), m.get_cost_value(x))


def test_cost_critic_gradient_does_not_touch_the_actor():
    m = LagrangianActorCritic(OBS, ACT, continuous=True)
    loss = (m.get_cost_value(torch.randn(8, OBS)) ** 2).mean()
    loss.backward()
    assert all(p.grad is None or torch.all(p.grad == 0)
               for p in m.ac.actor.parameters()), "cost critic leaked into the actor"


# ------------------------------------------------------------ BC handoff
def _bc_ckpt(tmp_path):
    from bc.train import train_bc
    from tests.test_bc_train import _synthetic

    d = _synthetic(tmp_path, n_ep=30, ep_len=10)
    train_bc(d, tmp_path / "bc.pt", epochs=4, seed=0, verbose=False)
    return tmp_path / "bc.pt"


def test_bc_checkpoint_loads_into_the_actor_and_leaves_the_cost_critic_fresh(tmp_path):
    """A BC checkpoint carries NO information about the value of future
    constraint cost. Initialising the cost critic from it would assert an
    equivalence that does not hold."""
    p = _bc_ckpt(tmp_path)
    m = LagrangianActorCritic(8, 2, continuous=True)
    before = {k: v.clone() for k, v in m.cost_critic.state_dict().items()}
    m.load_bc(str(p))

    ck = torch.load(p, weights_only=False)
    for k, v in ck["state_dict"].items():
        torch.testing.assert_close(m.bc_compatible_state_dict()[k], v)
    for k, v in m.cost_critic.state_dict().items():
        torch.testing.assert_close(v, before[k]), "cost critic must stay fresh"


def test_bc_load_is_strict(tmp_path):
    p = _bc_ckpt(tmp_path)
    with pytest.raises(RuntimeError):
        LagrangianActorCritic(8, 3, continuous=True).load_bc(str(p))


def test_initialised_policy_acts_like_the_bc_policy(tmp_path):
    p = _bc_ckpt(tmp_path)
    bc = ActorCritic(8, 2, continuous=True)
    bc.load_state_dict(torch.load(p, weights_only=False)["state_dict"])
    m = LagrangianActorCritic(8, 2, continuous=True)
    m.load_bc(str(p))
    x = np.random.default_rng(0).normal(size=(12, 8)).astype(np.float32)
    np.testing.assert_allclose(m.act(x, deterministic=True),
                               bc.act(x, deterministic=True), rtol=1e-6)


# -------------------------------------------------------- lambda dynamics
def _dual(lam, j_c, limit, lr=0.035, lo=0.0, hi=100.0):
    """The update implemented in ppo_lag/train.py."""
    return float(np.clip(lam + lr * (j_c - limit), lo, hi))


def test_lambda_rises_when_cost_exceeds_budget_and_falls_below_it():
    assert _dual(1.0, j_c=5.0, limit=1.0) > 1.0
    assert _dual(1.0, j_c=0.0, limit=1.0) < 1.0


def test_lambda_is_never_negative():
    lam = 0.0
    for _ in range(200):
        lam = _dual(lam, j_c=0.0, limit=1.0)   # relentless downward pressure
    assert lam == 0.0


def test_lambda_is_projected_below_the_ceiling():
    lam = 0.0
    for _ in range(10_000):
        lam = _dual(lam, j_c=1e6, limit=1.0)
    assert lam == 100.0, "unbounded lambda would swamp the task advantage entirely"


def test_lambda_is_stationary_exactly_at_the_budget():
    assert _dual(3.0, j_c=1.0, limit=1.0) == 3.0


# ------------------------------------------------- reward / cost separation
def test_combined_advantage_reduces_to_vanilla_ppo_at_lambda_zero():
    """lambda = 0 must recover PPO's objective EXACTLY, or the two algorithms
    are not comparable at initialisation."""
    a_r = torch.randn(64)
    a_c = torch.randn(64)
    lam = 0.0
    adv = (a_r - lam * a_c) / (1.0 + lam)
    torch.testing.assert_close(adv, a_r)


def test_cost_advantage_is_subtracted_not_added():
    """Sign convention: a transition that RAISES expected cost must be made LESS
    likely. Flipping this would optimise for violating."""
    a_r = torch.zeros(4)
    a_c = torch.tensor([1.0, 1.0, -1.0, -1.0])
    adv = (a_r - 2.0 * a_c) / (1.0 + 2.0)
    assert adv[0] < 0 and adv[2] > 0


def test_env_keeps_task_reward_and_cost_separate():
    """The whole experiment rests on this: `info["cost"]` must never be folded
    into `reward` by the environment."""
    gym = pytest.importorskip("gymnasium")
    pytest.importorskip("gymnasium_robotics")
    import gymnasium_robotics  # noqa: F401

    gym.register_envs(gymnasium_robotics)
    from envs.continuous_constraints import (
        ContinuousConstraintConfig,
        ContinuousConstraintWrapper,
    )

    cfg = ContinuousConstraintConfig(
        kind="static", boxes=[[-0.50, 0.00, 2.70, 1.70]], shape="cost_only",
        penalty=-1.0, cost=1.0,
    )
    env = ContinuousConstraintWrapper(
        gym.make("PointMaze_UMaze-v3", continuing_task=False), cfg)
    env.reset(seed=0)
    saw_cost = False
    for _ in range(120):
        _o, r, term, trunc, info = env.step(env.action_space.sample())
        # shape="cost_only" adds nothing to reward, so a sparse env's reward
        # must stay in {0, 1} even on steps that incur cost.
        assert r in (0.0, 1.0), f"cost leaked into reward: {r}"
        saw_cost |= info["cost"] > 0
        if term or trunc:
            break
    env.close()
    assert saw_cost, "test never exercised a violating step"


# --------------------------------------------------------------- config
def test_lag_config_validation():
    for bad in (dict(cost_limit=-1.0), dict(lambda_lr=-0.1),
                dict(lambda_init=-1.0), dict(lambda_max=0.0)):
        with pytest.raises(ValueError):
            a = LagArgs(env_id="PointMaze_UMaze-v3", **bad)
            a.finalize()


def test_lag_config_is_a_superset_of_ppo_args():
    import dataclasses

    from ppo.config import Args

    lag = {f.name for f in dataclasses.fields(LagArgs)}
    assert {f.name for f in dataclasses.fields(Args)} <= lag


# ------------------------------------------------- the training loop itself
#
# Everything above this line re-derives a FORMULA. None of it touches the
# training loop, and that is exactly how the action-dtype bug below survived
# 16 passing tests: `ppo_lag/train.py` built its two RolloutBuffers from a
# shared kwargs dict that omitted `action_dtype`, so both defaulted to
# `torch.long` and every continuous action was truncated to an integer.
# PointMaze actions live in [-1, 1], so they collapsed to -1/0/1 (mostly 0).
# The stored log-prob still described the real sampled action, so the PPO
# ratio was garbage from the very first minibatch: measured ratio mean 2.57,
# range 0.0002-62.7, approx_kl ~5 where vanilla PPO gives ~0.01.
#
# CLAUDE.md names this invariant explicitly for the continuous path. These two
# tests exercise it end to end rather than restating the algebra.

def test_lagrangian_buffer_does_not_truncate_continuous_actions():
    """A Box action stored in the buffer must come back bit-for-bit.

    This is the unit-level form of the bug: with the default action_dtype the
    stored action is silently floor-ed toward zero.
    """
    from ppo.buffer import RolloutBuffer

    act = torch.tensor([[0.37, -0.82], [-0.05, 0.61]])
    buf = RolloutBuffer(
        num_steps=1, num_envs=2, obs_shape=(OBS,), action_shape=(ACT,),
        device=torch.device("cpu"), action_dtype=torch.float32,
    )
    buf.add(0, obs=torch.zeros(2, OBS), action=act, logprob=torch.zeros(2),
            reward=torch.zeros(2), done=torch.zeros(2), value=torch.zeros(2))
    torch.testing.assert_close(buf.actions[0], act)

    # and the failure mode itself, so the test documents what goes wrong
    bad = RolloutBuffer(
        num_steps=1, num_envs=2, obs_shape=(OBS,), action_shape=(ACT,),
        device=torch.device("cpu"), action_dtype=torch.long,
    )
    bad.add(0, obs=torch.zeros(2, OBS), action=act, logprob=torch.zeros(2),
            reward=torch.zeros(2), done=torch.zeros(2), value=torch.zeros(2))
    assert not torch.allclose(bad.actions[0].float(), act), (
        "torch.long buffer must truncate -- if this ever passes, the guard below "
        "is testing nothing"
    )


@pytest.mark.slow
def test_ratio_is_exactly_one_before_any_gradient_step(tmp_path):
    """exp(new_logp - old_logp) must be 1 on the first minibatch of the first
    epoch, because no parameter has moved yet.

    This is THE continuous-action invariant from CLAUDE.md. If it does not
    hold, `approx_kl` is meaningless, the clipped surrogate clips against noise
    and the run silently optimises nothing. Pendulum rather than PointMaze so
    the test needs no MuJoCo and finishes in seconds.
    """
    import os
    import re
    import subprocess
    import sys

    root = pathlib.Path(__file__).resolve().parents[1]
    env = dict(os.environ, PPO_LAG_DEBUG_RATIO="1", OMP_NUM_THREADS="2",
               CUDA_VISIBLE_DEVICES="")
    out = subprocess.run(
        [sys.executable, "-m", "ppo_lag.train", "--config", "configs/pendulum.yaml",
         "--exp_name", "pytest_ratio", "--seed", "1",
         "--total_timesteps", "512", "--num_envs", "2", "--num_steps", "128",
         "--num_minibatches", "2", "--update_epochs", "1"],
        cwd=root, env=env, text=True, capture_output=True, timeout=600,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    m = re.search(r"ratio mean=([\d.]+) min=([\d.]+) max=([\d.]+)", out.stdout)
    assert m, f"diagnostic line missing from stdout:\n{out.stdout[-2000:]}"
    mean, lo, hi = (float(g) for g in m.groups())
    assert abs(mean - 1.0) < 1e-4, f"ratio mean {mean} != 1"
    assert abs(lo - 1.0) < 1e-3 and abs(hi - 1.0) < 1e-3, f"ratio range [{lo}, {hi}]"
