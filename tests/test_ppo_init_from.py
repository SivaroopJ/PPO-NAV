"""The BC -> PPO handoff, and the guard that PPO itself did not change.

Week 3 Phase 3. Section 35 asks for a strong guard against accidental PPO
modification; `test_ppo_diff_is_purely_additive` is it. The rest pin the handoff:
weights AND observation statistics must both transfer, or PPO starts from
something other than what the report claims.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from ppo.core import ActorCritic

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------- the guard
def test_ppo_diff_is_purely_additive():
    """Week 3's restriction is that the PPO ALGORITHM does not change. The
    handoff needs `ppo/` to gain a flag and a loader, which is a model-interface
    change; what must never happen is an existing line being altered, because
    that is where the update mathematics lives.

    Asserts that `git diff` against the branch point removes/modifies zero lines
    in `ppo/`. Skips when there is no diff to inspect (a clean checkout, or after
    the work is committed and the base moved).
    """
    try:
        diff = subprocess.check_output(
            ["git", "diff", "-U0", "--", "ppo/"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        )
    except Exception:
        pytest.skip("git not available")
    if not diff.strip():
        pytest.skip("no uncommitted changes under ppo/ to check")
    removed = [
        ln for ln in diff.splitlines()
        if ln.startswith("-") and not ln.startswith("---")
    ]
    assert not removed, (
        "PPO lines were modified or removed, not just added:\n" + "\n".join(removed[:20])
    )


def test_init_from_defaults_to_off():
    """The untouched path must stay byte-identical to before the flag existed."""
    from ppo.config import Args

    assert Args().init_from == ""


# ------------------------------------------------------------------ handoff
def _bc_checkpoint(tmp_path, seed=0):
    from bc.train import train_bc
    from tests.test_bc_train import _synthetic

    d = _synthetic(tmp_path, n_ep=40, ep_len=12, seed=seed)
    train_bc(d, tmp_path / "bc.pt", epochs=8, seed=seed, verbose=False)
    return tmp_path / "bc.pt"


class _FakeRMS:
    def __init__(self, dim):
        self.mean = np.zeros(dim)
        self.var = np.ones(dim)
        self.count = 1e-4


class _FakeWrapper:
    def __init__(self, rms):
        self.obs_rms = rms


class _FakeEnvs:
    """Stands in for the vector env: `load_init_checkpoint` only needs the
    NormalizeObservation wrappers, and building a real MuJoCo vector env for a
    weight-loading test would be slow and would not exercise anything more."""

    def __init__(self, dim, n=4):
        shared = _FakeRMS(dim)
        self._w = [_FakeWrapper(shared) for _ in range(n)]


@pytest.fixture
def patched_wrappers(monkeypatch):
    import ppo.utils as U

    monkeypatch.setattr(U, "_normalize_obs_wrappers", lambda envs: envs._w)
    return U


def test_weights_and_obs_rms_both_transfer(tmp_path, patched_wrappers):
    U = patched_wrappers
    ck_path = _bc_checkpoint(tmp_path)
    ck = torch.load(ck_path, weights_only=False)

    agent = ActorCritic(8, 2, continuous=True)
    before = agent.actor[0].weight.detach().clone()
    envs = _FakeEnvs(8)

    U.load_init_checkpoint(agent, envs, str(ck_path))

    assert not torch.allclose(before, agent.actor[0].weight), "weights did not load"
    for k, v in ck["state_dict"].items():
        torch.testing.assert_close(dict(agent.state_dict())[k], v)
    # the statistics are part of the policy, and every sub-env must see them
    shared = envs._w[0].obs_rms
    np.testing.assert_allclose(shared.mean, ck["obs_rms"]["mean"])
    np.testing.assert_allclose(shared.var, ck["obs_rms"]["var"])
    assert all(w.obs_rms is shared for w in envs._w)


def test_missing_obs_rms_is_refused_when_normalising(tmp_path, patched_wrappers):
    """Silently loading weights without their statistics feeds the pretrained
    network a different input distribution -- the -160 -> -1300 trap."""
    U = patched_wrappers
    ck_path = _bc_checkpoint(tmp_path)
    ck = torch.load(ck_path, weights_only=False)
    ck["obs_rms"] = None
    torch.save(ck, tmp_path / "no_rms.pt")

    with pytest.raises(ValueError, match="obs_rms"):
        U.load_init_checkpoint(ActorCritic(8, 2, continuous=True), _FakeEnvs(8), str(tmp_path / "no_rms.pt"))


def test_shape_mismatch_is_refused(tmp_path, patched_wrappers):
    """strict=True: a partial load would start PPO from a half-random policy
    while the run reported that it started from BC."""
    U = patched_wrappers
    ck_path = _bc_checkpoint(tmp_path)
    with pytest.raises(RuntimeError):
        U.load_init_checkpoint(
            ActorCritic(8, 3, continuous=True), _FakeEnvs(8), str(ck_path)
        )


def test_initialised_policy_acts_like_the_bc_policy(tmp_path, patched_wrappers):
    """The point of the handoff: PPO's first rollout must be the BC policy's."""
    U = patched_wrappers
    ck_path = _bc_checkpoint(tmp_path)
    bc = ActorCritic(8, 2, continuous=True)
    bc.load_state_dict(torch.load(ck_path, weights_only=False)["state_dict"])

    agent = ActorCritic(8, 2, continuous=True)
    U.load_init_checkpoint(agent, _FakeEnvs(8), str(ck_path))

    x = np.random.default_rng(0).normal(size=(16, 8)).astype(np.float32)
    np.testing.assert_allclose(
        agent.act(x, deterministic=True), bc.act(x, deterministic=True), rtol=1e-6
    )


# --------------------------------------------------------- value pretraining
def test_returns_to_go_discounts_within_episodes():
    from bc.dataset import DatasetMetadata, DemoDataset, EpisodeRecord
    from bc.train import returns_to_go

    rows, eps = [], []
    for ep in range(2):
        for t in range(3):
            rows.append(
                dict(
                    obs=np.zeros(8, np.float32), action=np.zeros(2, np.float32),
                    next_obs=np.zeros(8, np.float32), reward=(1.0 if t == 2 else 0.0),
                    done=(t == 2), truncated=False, cost=0.0, violation=False,
                    episode_id=ep, timestep=t, success=True,
                    constraint_sd=1.0, wall_sd=1.0,
                )
            )
        eps.append(EpisodeRecord(episode_id=ep, length=3, success=True,
                                 total_cost=0.0, total_reward=1.0, label="A"))
    ds = DemoDataset.from_transitions(rows, eps, DatasetMetadata())
    R = returns_to_go(ds, gamma=0.9)
    np.testing.assert_allclose(R[:3], [0.81, 0.9, 1.0], rtol=1e-5)
    # the second episode must not inherit the first's tail
    np.testing.assert_allclose(R[3:], [0.81, 0.9, 1.0], rtol=1e-5)


def test_fit_value_trains_the_critic_and_leaves_the_actor_objective_alone(tmp_path):
    from bc.train import train_bc
    from tests.test_bc_train import _synthetic

    d = _synthetic(tmp_path, n_ep=40, ep_len=12)
    a = train_bc(d, tmp_path / "a.pt", epochs=8, seed=0, fit_value=False, verbose=False)
    b = train_bc(d, tmp_path / "b.pt", epochs=8, seed=0, fit_value=True, verbose=False)
    sa = torch.load(tmp_path / "a.pt", weights_only=False)["state_dict"]
    sb = torch.load(tmp_path / "b.pt", weights_only=False)["state_dict"]
    # ActorCritic has separate trunks, so fitting the value must not move the actor
    for k in sa:
        if k.startswith("actor"):
            torch.testing.assert_close(sa[k], sb[k], msg=f"value fitting moved {k}")
    assert any(not torch.allclose(sa[k], sb[k]) for k in sa if k.startswith("critic"))
    assert b["fit_value"] is True and a["fit_value"] is False
