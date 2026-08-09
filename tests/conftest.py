import numpy as np
import pytest

import envs  # noqa: F401  -- side effect: registers GridNav-v0
from envs.grid_nav import GridNavConfig, GridNavEnv

GAMMA = 0.99
GAE_LAMBDA = 0.95


@pytest.fixture
def env():
    """A fresh 5x5 v0 env, seeded."""
    e = GridNavEnv(render_mode="rgb_array")
    e.reset(seed=0)
    return e


@pytest.fixture
def cfg():
    return GridNavConfig()


def make_env_at(agent, goal, **kwargs):
    """An env reset to an exact layout — the basis of every hand-checkable test."""
    e = GridNavEnv(**kwargs)
    e.reset(seed=0, options={"agent": agent, "goal": goal})
    return e


def reference_gae(rewards, values, dones, last_value, last_done, gamma, gae_lambda):
    """Transcribed verbatim from cleanrl ppo.py:218-231 (pristine upstream).

    Kept as plain numpy and kept SEPARATE from the implementation under test, so
    the property test in test_gae.py compares two independently written loops.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    dones = np.asarray(dones, dtype=np.float64)
    num_steps = rewards.shape[0]
    advantages = np.zeros_like(rewards)
    lastgaelam = 0.0
    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            nextnonterminal = 1.0 - np.asarray(last_done, dtype=np.float64)
            nextvalues = np.asarray(last_value, dtype=np.float64)
        else:
            nextnonterminal = 1.0 - dones[t + 1]
            nextvalues = values[t + 1]
        delta = rewards[t] + gamma * nextvalues * nextnonterminal - values[t]
        advantages[t] = lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
    return advantages, advantages + values
