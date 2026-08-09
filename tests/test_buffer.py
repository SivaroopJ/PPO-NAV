"""Specification for ppo/buffer.py storage and minibatching (GAE lives in test_gae.py).

    pytest tests/test_buffer.py -q
"""

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.needs_ppo

T, N, OBS_DIM = 8, 4, 5


@pytest.fixture
def buf():
    from ppo.buffer import RolloutBuffer

    return RolloutBuffer(T, N, (OBS_DIM,), (), torch.device("cpu"))


def test_allocation_shapes(buf):
    assert buf.obs.shape == (T, N, OBS_DIM)
    assert buf.actions.shape == (T, N)
    assert buf.logprobs.shape == (T, N)
    assert buf.rewards.shape == (T, N)
    assert buf.dones.shape == (T, N)
    assert buf.values.shape == (T, N)


def test_add_roundtrip(buf):
    obs = torch.arange(N * OBS_DIM, dtype=torch.float32).reshape(N, OBS_DIM)
    action = torch.tensor([0, 1, 2, 3])
    logprob = torch.tensor([-0.1, -0.2, -0.3, -0.4])
    reward = torch.tensor([1.0, 2.0, 3.0, 4.0])
    done = torch.tensor([0.0, 1.0, 0.0, 1.0])
    value = torch.tensor([0.5, 0.6, 0.7, 0.8])

    buf.add(3, obs, action, logprob, reward, done, value)

    torch.testing.assert_close(buf.obs[3], obs)
    torch.testing.assert_close(buf.actions[3].float(), action.float())
    torch.testing.assert_close(buf.logprobs[3], logprob)
    torch.testing.assert_close(buf.rewards[3], reward)
    torch.testing.assert_close(buf.dones[3], done)
    torch.testing.assert_close(buf.values[3], value)
    assert buf.rewards[2].abs().sum() == 0, "wrote to the wrong timestep"


def test_add_does_not_alias_the_caller(buf):
    """Storing a reference instead of copying means the next env step silently
    rewrites history."""
    obs = torch.zeros(N, OBS_DIM)
    buf.add(0, obs, torch.zeros(N), torch.zeros(N), torch.zeros(N), torch.zeros(N), torch.zeros(N))
    obs += 99.0
    assert buf.obs[0].abs().sum() == 0, "buffer aliases the caller's tensor"


# ------------------------------------------------------------------ minibatch


def _fill(buf):
    """Tag every slot with a unique value so flattening order is checkable."""
    for t in range(T):
        buf.add(
            t,
            torch.full((N, OBS_DIM), float(t)),
            torch.arange(N),
            torch.zeros(N),
            torch.zeros(N),
            torch.zeros(N),
            torch.zeros(N),
        )
    buf.compute_returns_and_advantages(torch.zeros(N), torch.zeros(N), 0.99, 0.95)
    return buf


def test_minibatch_covers_every_sample_exactly_once(buf):
    """Over one epoch the minibatches must PARTITION the batch. Sampling with
    replacement would silently reweight the data."""
    _fill(buf)
    rng = np.random.default_rng(0)
    seen = []
    for mb in buf.minibatches(4, rng):
        seen.append(mb["obs"][:, 0].numpy())
    flat = np.concatenate(seen)
    assert flat.size == T * N
    # every (step, env) slot contributed exactly once; obs encodes the step
    counts = np.bincount(flat.astype(int), minlength=T)
    np.testing.assert_array_equal(counts, np.full(T, N))


def test_minibatch_count_and_size(buf):
    _fill(buf)
    mbs = list(buf.minibatches(4, np.random.default_rng(0)))
    assert len(mbs) == 4
    for mb in mbs:
        assert mb["obs"].shape == (T * N // 4, OBS_DIM)


def test_minibatch_keys(buf):
    _fill(buf)
    mb = next(iter(buf.minibatches(4, np.random.default_rng(0))))
    for key in ("obs", "actions", "logprobs", "advantages", "returns", "values"):
        assert key in mb, f"minibatch is missing {key!r}"


def test_minibatch_is_shuffled(buf):
    """If it is not shuffled, correlated consecutive timesteps land in the same
    minibatch and the gradient estimate is much worse."""
    _fill(buf)
    first = next(iter(buf.minibatches(4, np.random.default_rng(0))))["obs"][:, 0].numpy()
    assert len(set(first.tolist())) > 1, "minibatch contains a single timestep -- not shuffled"


def test_minibatch_rng_is_reproducible(buf):
    _fill(buf)
    a = [mb["obs"][:, 0].numpy() for mb in buf.minibatches(4, np.random.default_rng(7))]
    b = [mb["obs"][:, 0].numpy() for mb in buf.minibatches(4, np.random.default_rng(7))]
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_flatten_order_is_step_major(buf):
    """cleanrl reshapes (T, N, ...) -> (T*N, ...), so index k maps to
    (step k // N, env k % N). Getting this wrong misaligns obs with actions."""
    _fill(buf)
    flat = buf.obs.reshape(-1, OBS_DIM)
    for k in (0, 1, N, N + 1, T * N - 1):
        torch.testing.assert_close(flat[k], buf.obs[k // N, k % N])
