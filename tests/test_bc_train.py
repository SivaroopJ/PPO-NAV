"""Specification for BC training and the BC -> PPO handoff (`bc/train.py`).

Week 3 Phase 2. The load-bearing property is that a BC checkpoint is
INDISTINGUISHABLE from a PPO checkpoint to everything downstream: Phase 3 hands
it to unchanged PPO, and `scripts/eval.py` scores it on the same yardstick as
every trained policy. If that breaks, Phase 3 either crashes or -- far worse --
silently loads a subset of the weights and reports a number that means nothing.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from bc.dataset import DatasetMetadata, DemoDataset, EpisodeRecord
from bc.train import compute_obs_rms, episode_split, normalize, train_bc
from ppo.core import ActorCritic

OBS_DIM, ACT_DIM = 8, 2


def _synthetic(tmp_path, n_ep=40, ep_len=12, seed=0):
    """A learnable mapping: action is a fixed linear function of the observation,
    so BC must drive the loss down or something is wrong with the trainer itself.
    """
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(OBS_DIM, ACT_DIM)) * 0.3
    rows, eps = [], []
    for ep in range(n_ep):
        for t in range(ep_len):
            o = rng.normal(size=OBS_DIM).astype(np.float32)
            a = np.tanh(o @ W).astype(np.float32)
            rows.append(
                dict(
                    obs=o, action=a, next_obs=o, reward=0.0, done=(t == ep_len - 1),
                    truncated=False, cost=0.0, violation=False, episode_id=ep,
                    timestep=t, success=True, constraint_sd=1.0, wall_sd=0.5,
                )
            )
        eps.append(
            EpisodeRecord(
                episode_id=ep, length=ep_len, success=True, total_cost=0.0,
                total_reward=1.0, label="A", seed=ep,
            )
        )
    ds = DemoDataset.from_transitions(
        rows, eps, DatasetMetadata(env_id="PointMaze_UMaze-v3")
    )
    p = tmp_path / "d.npz"
    ds.save(p)
    return p


# ----------------------------------------------------------------- transforms
def test_normalize_matches_the_evaluator_transform():
    """Must be byte-for-byte `scripts/eval.py::_ObsNormalizer`, including the
    +-10 clip. A mismatch means BC trains on one input distribution and is
    evaluated on another, with no error raised."""
    from scripts.eval import _ObsNormalizer

    rng = np.random.default_rng(0)
    obs = rng.normal(size=(200, OBS_DIM)) * 5 + 2
    rms = compute_obs_rms(obs)
    np.testing.assert_allclose(normalize(obs, rms), _ObsNormalizer(rms)(obs), rtol=1e-6)


def test_normalize_clips_extreme_values():
    rms = {"mean": np.zeros(OBS_DIM), "var": np.ones(OBS_DIM), "count": 1.0}
    out = normalize(np.full((1, OBS_DIM), 1e6), rms)
    assert np.all(out == 10.0)


# --------------------------------------------------------------------- splits
def test_split_is_by_episode_not_transition(tmp_path):
    """A transition-level split puts near-duplicate states on both sides and the
    validation loss then measures memorisation."""
    ds = DemoDataset.load(_synthetic(tmp_path))
    tr, va = episode_split(ds, 0.25, seed=0)
    assert tr.sum() + va.sum() == len(ds)
    tr_eps = set(ds.columns["episode_id"][tr].tolist())
    va_eps = set(ds.columns["episode_id"][va].tolist())
    assert tr_eps.isdisjoint(va_eps), "an episode appears in both splits"
    assert va_eps, "validation split is empty"


def test_zero_val_frac_uses_everything(tmp_path):
    ds = DemoDataset.load(_synthetic(tmp_path))
    tr, va = episode_split(ds, 0.0, seed=0)
    assert tr.all() and not va.any()


# ------------------------------------------------------------------- training
def test_bc_reduces_loss_on_a_learnable_mapping(tmp_path):
    # 1,920 transitions / 60 epochs. The default fixture (480 transitions,
    # 25 epochs) does learn -- NLL 2.13 -> 1.75 -- but only by 0.38, which is too
    # close to any threshold worth asserting; a test that sits on the margin
    # fails for reasons unrelated to the code under test.
    s = train_bc(
        _synthetic(tmp_path, n_ep=120, ep_len=16), tmp_path / "m.pt",
        epochs=60, seed=0, verbose=False,
    )
    first, last = s["history"][0]["train_nll"], s["history"][-1]["train_nll"]
    assert last < first - 0.5, f"BC did not learn: {first:.3f} -> {last:.3f}"
    assert s["final_val_mse"] < 0.01, "the mapping is deterministic; BC should fit it closely"


def test_bc_is_deterministic_given_a_seed(tmp_path):
    d = _synthetic(tmp_path)
    a = train_bc(d, tmp_path / "a.pt", epochs=6, seed=3, verbose=False)
    b = train_bc(d, tmp_path / "b.pt", epochs=6, seed=3, verbose=False)
    assert a["final_train_nll"] == pytest.approx(b["final_train_nll"], rel=1e-9)
    sa = torch.load(tmp_path / "a.pt", weights_only=False)["state_dict"]
    sb = torch.load(tmp_path / "b.pt", weights_only=False)["state_dict"]
    for k in sa:
        torch.testing.assert_close(sa[k], sb[k])


def test_positive_only_filters_violating_episodes(tmp_path):
    ds = DemoDataset.load(_synthetic(tmp_path, n_ep=20))
    ds.episodes[0].label = "B"
    ds.episodes[0].total_cost = 3.0
    p = tmp_path / "mixed.npz"
    ds.save(p)
    s = train_bc(p, tmp_path / "m.pt", epochs=2, verbose=False)
    assert s["episodes_used"] == 19, "the violating episode must be excluded from Dataset A"


# ----------------------------------------------------- checkpoint compatibility
def test_checkpoint_has_exactly_the_ppo_keys(tmp_path):
    train_bc(_synthetic(tmp_path), tmp_path / "m.pt", epochs=2, verbose=False)
    ck = torch.load(tmp_path / "m.pt", weights_only=False)
    assert set(ck) == {"state_dict", "args", "global_step", "obs_rms"}, (
        "a BC checkpoint must be shaped exactly like a PPO one, or eval.py and "
        "the Phase 3 handoff diverge"
    )
    assert ck["args"]["normalize_obs"] is True
    assert ck["args"]["env_id"] == "PointMaze_UMaze-v3"
    assert set(ck["obs_rms"]) == {"mean", "var", "count"}


def test_ppo_actorcritic_loads_a_bc_checkpoint_strictly(tmp_path):
    """THE PHASE 3 HANDOFF. `strict=True` is the point: a non-strict load would
    silently accept a partial match and PPO would start from a half-random
    policy while the report claimed it started from BC."""
    train_bc(_synthetic(tmp_path), tmp_path / "m.pt", epochs=2, verbose=False)
    ck = torch.load(tmp_path / "m.pt", weights_only=False)
    agent = ActorCritic(OBS_DIM, ACT_DIM, continuous=True)
    missing = agent.load_state_dict(ck["state_dict"], strict=True)
    assert not getattr(missing, "missing_keys", []) and not getattr(missing, "unexpected_keys", [])


def test_loaded_policy_reproduces_training_time_actions(tmp_path):
    """Weights alone are not the policy: obs_rms is part of it. Reloading and
    re-normalising must give the same deterministic action."""
    d = _synthetic(tmp_path)
    train_bc(d, tmp_path / "m.pt", epochs=4, seed=0, verbose=False)
    ck = torch.load(tmp_path / "m.pt", weights_only=False)
    agent = ActorCritic(OBS_DIM, ACT_DIM, continuous=True)
    agent.load_state_dict(ck["state_dict"])
    agent.eval()

    ds = DemoDataset.load(d)
    obs = ds.columns["obs"][:16]
    x = normalize(obs, ck["obs_rms"])
    with torch.no_grad():
        a1 = agent.actor(torch.as_tensor(x))
        a2 = agent.act(x, deterministic=True)
    np.testing.assert_allclose(a1.numpy(), a2, rtol=1e-5)


def test_obs_rms_comes_from_the_training_split_only(tmp_path):
    """Computing statistics over the whole set leaks validation data into the
    input transform, and the validation number is the only evidence BC
    generalises."""
    d = _synthetic(tmp_path, n_ep=40)
    train_bc(d, tmp_path / "m.pt", epochs=1, val_frac=0.25, seed=0, verbose=False)
    ck = torch.load(tmp_path / "m.pt", weights_only=False)
    ds = DemoDataset.load(d)
    full = compute_obs_rms(ds.columns["obs"].astype(np.float64))
    assert not np.allclose(ck["obs_rms"]["mean"], full["mean"]), (
        "obs_rms matches the FULL dataset -- the validation split leaked in"
    )
    tr, _va = episode_split(ds, 0.25, seed=0)
    expect = compute_obs_rms(ds.columns["obs"].astype(np.float64)[tr])
    np.testing.assert_allclose(ck["obs_rms"]["mean"], expect["mean"], rtol=1e-9)
