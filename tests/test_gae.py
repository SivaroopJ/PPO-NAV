"""The specification for ppo/buffer.py. Red until you implement it — that is the point.

    pytest tests/test_gae.py -q

Every expected value below was computed independently and verified. Cases A-E
are hand-derivable; the derivations are in the docstrings so you can check the
numbers rather than trust them.

Why this file matters more than any other test: a GAE bug does not crash and
does not obviously fail. It makes learning quietly worse, and you will suspect
your network, your hyperparameters and your environment first. Case B in
particular fails ONLY with the classic off-by-one, and Case A passes with it —
which is exactly why both exist.
"""

import numpy as np
import pytest
import torch

from .conftest import reference_gae

pytestmark = pytest.mark.needs_ppo

GAMMA = 0.99
LAM = 0.95


def gae(rewards, values, dones, last_value, last_done, gamma=GAMMA, gae_lambda=LAM):
    """Call the implementation under test with (T, N) tensors."""
    from ppo.buffer import compute_gae

    def col(x):
        arr = np.asarray(x, dtype=np.float32)
        return torch.as_tensor(arr.reshape(len(arr), -1) if arr.ndim == 1 else arr)

    adv, ret = compute_gae(
        col(rewards),
        col(values),
        col(dones),
        torch.as_tensor(np.atleast_1d(np.asarray(last_value, np.float32))),
        torch.as_tensor(np.atleast_1d(np.asarray(last_done, np.float32))),
        gamma,
        gae_lambda,
    )
    return adv.numpy(), ret.numpy()


# ---------------------------------------------------------------- Case A


def test_case_a_no_episode_boundaries():
    """Plain recursion, bootstrap from zero.

    t=3: delta = 1 + 0.99*0.0 - 0.5 = 0.5          -> A_3 = 0.5
    t=2: delta = 1 + 0.99*0.5 - 0.5 = 0.995        -> A_2 = 0.995 + 0.9405*0.5
                                                          = 1.46525
    NOTE: this case passes even with the dones[t] / dones[t+1] off-by-one,
    because there are no boundaries. See Case B.
    """
    adv, ret = gae([1.0] * 4, [0.5] * 4, [0.0] * 4, 0.0, 0.0)
    expected = np.array([3.2268701013, 2.3730676250, 1.4652500000, 0.5]).reshape(4, 1)
    np.testing.assert_allclose(adv, expected, rtol=1e-6)
    np.testing.assert_allclose(ret, expected + 0.5, rtol=1e-6)


# ---------------------------------------------------------------- Case B


def test_case_b_episode_boundary_cuts_the_recursion():
    """THE important case. dones = [0,0,1,0] means s_2 starts a fresh episode.

    t=3: nnt = 1-last_done = 1, nv = 1.5
         delta = 4 + 0.99*1.5 - 1.2 = 4.285              -> A_3 = 4.285
    t=2: nnt = 1-dones[3] = 1,   nv = values[3] = 1.2
         delta = 3 + 1.188 - 1.0 = 3.188
         A_2 = 3.188 + 0.9405*4.285 = 7.2180425
    t=1: nnt = 1-dones[2] = 0    <-- recursion CUT, this is the whole point
         delta = 2 + 0 - 0.8 = 1.2                       -> A_1 = 1.2
    t=0: nnt = 1-dones[1] = 1,   nv = 0.8
         delta = 1 + 0.792 - 0.5 = 1.292
         A_0 = 1.292 + 0.9405*1.2 = 2.4206

    An implementation indexing dones[t] instead of dones[t+1] produces
    [5.120776, 4.071, 2.0, 4.285] here — and passes Case A unchanged.
    """
    adv, ret = gae([1.0, 2.0, 3.0, 4.0], [0.5, 0.8, 1.0, 1.2], [0.0, 0.0, 1.0, 0.0], 1.5, 0.0)
    expected = np.array([2.4206, 1.2000, 7.2180425, 4.2850]).reshape(4, 1)
    np.testing.assert_allclose(adv, expected, rtol=1e-6)
    np.testing.assert_allclose(
        ret, expected + np.array([0.5, 0.8, 1.0, 1.2]).reshape(4, 1), rtol=1e-6
    )


def test_case_b_rejects_the_off_by_one():
    """Explicitly assert the WRONG answer is not produced. Belt and braces:
    if someone loosens the tolerance on the test above, this still fires."""
    adv, _ = gae([1.0, 2.0, 3.0, 4.0], [0.5, 0.8, 1.0, 1.2], [0.0, 0.0, 1.0, 0.0], 1.5, 0.0)
    off_by_one = np.array([5.120776, 4.071, 2.0, 4.285]).reshape(4, 1)
    assert not np.allclose(adv, off_by_one, rtol=1e-4), (
        "compute_gae is masking with dones[t] instead of dones[t+1]: it is using "
        "'did the episode end here' where it needs 'does the NEXT state start a "
        "new episode'. See the docstring in ppo/buffer.py."
    )


# ------------------------------------------------------- Cases C, D (semantics)


def test_case_c_gamma_lambda_one_is_monte_carlo():
    """With gamma=lambda=1 and zero values, GAE degenerates to the undiscounted
    return-to-go. A semantic check, not just arithmetic."""
    adv, ret = gae([1.0, 1.0, 1.0], [0.0] * 3, [0.0] * 3, 0.0, 1.0, gamma=1.0, gae_lambda=1.0)
    expected = np.array([3.0, 2.0, 1.0]).reshape(3, 1)
    np.testing.assert_allclose(adv, expected, rtol=1e-6)
    np.testing.assert_allclose(ret, expected, rtol=1e-6)


def test_case_d_gamma_zero_is_immediate_advantage():
    """gamma=0 -> advantage is exactly reward - value, for ANY lambda."""
    rewards = [1.0, 2.0, 3.0]
    values = [0.5, 0.25, 2.0]
    for lam in (0.0, 0.5, 0.95, 1.0):
        adv, _ = gae(rewards, values, [0.0] * 3, 0.0, 0.0, gamma=0.0, gae_lambda=lam)
        expected = (np.array(rewards) - np.array(values)).reshape(3, 1)
        np.testing.assert_allclose(adv, expected, rtol=1e-6, err_msg=f"lambda={lam}")


# ---------------------------------------------------------------- Case E


def test_case_e_envs_are_independent():
    """Three sub-envs carrying Cases A, B and a constant column side by side.
    Catches broadcasting mistakes that an N=1 test cannot see."""
    rewards = np.array([[1.0, 1.0, 0.0], [1.0, 2.0, 0.0], [1.0, 3.0, 0.0], [1.0, 4.0, 0.0]])
    values = np.array([[0.5, 0.5, 0.0], [0.5, 0.8, 0.0], [0.5, 1.0, 0.0], [0.5, 1.2, 0.0]])
    dones = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    adv, _ = gae(rewards, values, dones, [0.0, 1.5, 0.0], [0.0, 0.0, 0.0])

    np.testing.assert_allclose(
        adv[:, 0], [3.2268701013, 2.3730676250, 1.4652500000, 0.5], rtol=1e-6
    )
    np.testing.assert_allclose(adv[:, 1], [2.4206, 1.2000, 7.2180425, 4.2850], rtol=1e-6)
    np.testing.assert_allclose(adv[:, 2], [0.0, 0.0, 0.0, 0.0], atol=1e-7)


# ---------------------------------------------------------------- Case F


def test_case_f_matches_reference_on_random_inputs():
    """Property test against an independently written numpy transcription of
    cleanrl ppo.py:218-231 (tests/conftest.py::reference_gae)."""
    rng = np.random.default_rng(0)
    for trial in range(200):
        T = int(rng.integers(1, 12))
        N = int(rng.integers(1, 5))
        rewards = rng.normal(size=(T, N)).astype(np.float32)
        values = rng.normal(size=(T, N)).astype(np.float32)
        dones = (rng.random((T, N)) < 0.1).astype(np.float32)
        last_value = rng.normal(size=N).astype(np.float32)
        last_done = (rng.random(N) < 0.1).astype(np.float32)
        gamma = float(rng.uniform(0.8, 0.999))
        lam = float(rng.uniform(0.5, 1.0))

        got_adv, got_ret = gae(rewards, values, dones, last_value, last_done, gamma, lam)
        want_adv, want_ret = reference_gae(
            rewards, values, dones, last_value, last_done, gamma, lam
        )
        np.testing.assert_allclose(
            got_adv, want_adv, rtol=1e-5, atol=1e-5, err_msg=f"trial {trial} T={T} N={N}"
        )
        np.testing.assert_allclose(got_ret, want_ret, rtol=1e-5, atol=1e-5)


def test_returns_equal_advantages_plus_values():
    """The invariant, asserted directly."""
    rng = np.random.default_rng(1)
    rewards = rng.normal(size=(6, 3)).astype(np.float32)
    values = rng.normal(size=(6, 3)).astype(np.float32)
    dones = (rng.random((6, 3)) < 0.2).astype(np.float32)
    adv, ret = gae(rewards, values, dones, rng.normal(size=3), np.zeros(3))
    np.testing.assert_allclose(ret, adv + values, rtol=1e-6)


# ---------------------------------------------------------------- Case G


def _buffer(T=2, N=1):
    from ppo.buffer import RolloutBuffer

    return RolloutBuffer(T, N, (4,), (), torch.device("cpu"))


def test_case_g_truncation_bootstrap_folds_value_into_reward():
    """PLAN.md's "#1 silent bug". A truncated episode did not really end, so the
    value of the cut-off future must be injected:

        rewards[step, idx] += gamma * V(final_obs)
        -0.01 + 0.99 * 2.0 == 1.97
    """
    buf = _buffer()
    buf.rewards[0, 0] = -0.01
    buf.add_truncation_bootstrap(0, np.array([0]), torch.tensor([2.0]), GAMMA)
    assert buf.rewards[0, 0].item() == pytest.approx(1.97, abs=1e-6)


def test_case_g_negative_control_untouched_rows():
    """Only the truncated sub-envs may be modified. A genuine TERMINATION, and
    any env not in env_idx, must be left exactly as it was."""
    buf = _buffer(T=2, N=3)
    buf.rewards[0] = torch.tensor([-0.01, -0.01, -0.01])
    buf.add_truncation_bootstrap(0, np.array([1]), torch.tensor([2.0]), GAMMA)
    assert buf.rewards[0, 0].item() == pytest.approx(-0.01)
    assert buf.rewards[0, 1].item() == pytest.approx(1.97, abs=1e-6)
    assert buf.rewards[0, 2].item() == pytest.approx(-0.01)
    assert buf.rewards[1].abs().sum().item() == pytest.approx(0.0), "wrong timestep touched"


def test_case_g_empty_index_is_a_noop():
    """No truncations this step -> nothing changes. The call site may or may not
    guard on idx.size, so this must be safe."""
    buf = _buffer()
    buf.rewards[0, 0] = -0.01
    buf.add_truncation_bootstrap(0, np.array([], dtype=np.int64), torch.zeros(0), GAMMA)
    assert buf.rewards[0, 0].item() == pytest.approx(-0.01)


def test_truncation_bootstrap_then_gae_is_consistent():
    """End-to-end: a truncated 1-step rollout must produce the same advantage as
    an equivalent non-terminal transition. This is what bootstrapping BUYS you."""
    buf = _buffer(T=1, N=1)
    buf.rewards[0, 0] = -0.01
    buf.values[0, 0] = 0.5
    buf.add_truncation_bootstrap(0, np.array([0]), torch.tensor([2.0]), GAMMA)
    buf.compute_returns_and_advantages(
        torch.zeros(1), torch.ones(1), GAMMA, LAM  # last_done=1: episode ended
    )
    # delta = (-0.01 + 0.99*2.0) + gamma*0*0 - 0.5 = 1.47
    assert buf.advantages[0, 0].item() == pytest.approx(1.47, abs=1e-5)
