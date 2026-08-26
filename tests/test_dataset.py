"""Specification for demonstration storage (`bc/dataset.py`).

Week 3 Phase 1. A poisoned dataset makes every downstream BC result
uninterpretable while everything still runs, so these are correctness tests, not
smoke tests. `test_stored_observations_match_a_live_env` is the section 24
no-leakage check and is the important one.
"""

from __future__ import annotations

import numpy as np
import pytest

from bc.dataset import (
    SCHEMA_VERSION,
    TRANSITION_FIELDS,
    DatasetMetadata,
    DemoDataset,
    EpisodeRecord,
)


def _row(ep, t, *, obs_dim=8, act_dim=2, cost=0.0, success=True, done=False):
    return dict(
        obs=np.full(obs_dim, float(t), np.float32),
        action=np.full(act_dim, 0.5, np.float32),
        next_obs=np.full(obs_dim, float(t + 1), np.float32),
        reward=1.0 if done else 0.0,
        done=done,
        truncated=False,
        cost=cost,
        violation=cost > 0,
        episode_id=ep,
        timestep=t,
        success=success,
        constraint_sd=0.5 - cost,
        wall_sd=0.4,
    )


def _tiny(costs=(0.0, 0.0, 1.0), unavoidable=(False, False, False)):
    rows, eps = [], []
    for ep, (c, un) in enumerate(zip(costs, unavoidable)):
        for t in range(4):
            rows.append(_row(ep, t, cost=c if t == 2 else 0.0, done=(t == 3)))
        eps.append(
            EpisodeRecord(
                episode_id=ep, length=4, success=True, total_cost=c, total_reward=1.0,
                label="B" if c > 0 else ("C" if un else "A"),
                start_inside=un, seed=ep,
            )
        )
    return DemoDataset.from_transitions(rows, eps, DatasetMetadata(env_id="test"))


# ------------------------------------------------------------------ structure
def test_all_required_columns_present_and_aligned():
    ds = _tiny()
    assert len(ds) == 12
    for k in TRANSITION_FIELDS:
        assert len(ds.columns[k]) == 12, f"column {k} is ragged"
    assert ds.obs.shape == (12, 8) and ds.action.shape == (12, 2)


def test_ragged_columns_are_rejected():
    ds = _tiny()
    bad = dict(ds.columns)
    bad["action"] = bad["action"][:-1]
    with pytest.raises(ValueError, match="ragged|rows"):
        DemoDataset(bad, ds.episodes, ds.metadata)


def test_missing_column_is_rejected():
    ds = _tiny()
    bad = {k: v for k, v in ds.columns.items() if k != "cost"}
    with pytest.raises(ValueError, match="missing"):
        DemoDataset(bad, ds.episodes, ds.metadata)


# ------------------------------------------------------------------ selection
def test_positive_only_excludes_violating_and_unavoidable():
    ds = _tiny(costs=(0.0, 1.0, 0.0), unavoidable=(False, False, True))
    pos = ds.positive_only()
    kept = {e.episode_id for e in pos.episodes}
    assert kept == {0}, (
        "positive_only must drop the violating episode AND the unavoidable-cost "
        "one, which no policy could have kept clean"
    )
    assert len(pos) == 4


def test_by_label_partitions_the_dataset():
    ds = _tiny(costs=(0.0, 1.0, 0.0), unavoidable=(False, False, True))
    a, b, c = ds.by_label("A"), ds.by_label("B"), ds.by_label("C")
    assert len(a) + len(b) + len(c) == len(ds)


def test_concat_renumbers_episode_ids():
    a, b = _tiny(), _tiny()
    both = DemoDataset.concat([a, b])
    assert len(both) == len(a) + len(b)
    ids = both.columns["episode_id"]
    assert len(np.unique(ids)) == len(a.episodes) + len(b.episodes), (
        "concat must renumber, or two episodes share an id and any per-episode "
        "grouping silently merges them"
    )
    assert len({e.episode_id for e in both.episodes}) == len(both.episodes)


# ---------------------------------------------------------------------- stats
def test_stats_report_the_phase1_quantities():
    ds = _tiny(costs=(0.0, 1.0, 0.0), unavoidable=(False, False, True))
    s = ds.stats()
    assert s["n_episodes"] == 3 and s["n_transitions"] == 12
    assert s["success_fraction"] == 1.0
    assert s["violating_episode_fraction"] == pytest.approx(1 / 3)
    assert s["unavoidable_episode_fraction"] == pytest.approx(1 / 3)
    assert s["violating_step_fraction"] == pytest.approx(1 / 12)
    assert set(s["label_counts"]) <= {"A", "B", "C"}
    assert s["length"]["median"] == 4


# ------------------------------------------------------------------------- io
def test_save_load_round_trip(tmp_path):
    ds = _tiny(costs=(0.0, 2.5, 0.0), unavoidable=(False, True, False))
    p = ds.save(tmp_path / "d.npz")
    back = DemoDataset.load(p)
    assert len(back) == len(ds)
    for k in TRANSITION_FIELDS:
        np.testing.assert_array_equal(back.columns[k], ds.columns[k], err_msg=k)
    assert [e.episode_id for e in back.episodes] == [e.episode_id for e in ds.episodes]
    assert [e.label for e in back.episodes] == [e.label for e in ds.episodes]
    assert [e.start_inside for e in back.episodes] == [e.start_inside for e in ds.episodes]
    assert back.metadata.env_id == "test"


def test_sidecar_json_is_written(tmp_path):
    import json

    ds = _tiny()
    ds.save(tmp_path / "d.npz")
    side = tmp_path / "d_metadata.json"
    assert side.exists(), "stats must be readable without loading the arrays"
    assert "stats" in json.loads(side.read_text())


def test_schema_version_mismatch_is_refused(tmp_path):
    ds = _tiny()
    p = ds.save(tmp_path / "d.npz")
    z = dict(np.load(p, allow_pickle=False))
    z["schema_version"] = np.array(SCHEMA_VERSION + 1)
    np.savez_compressed(p, **z)
    with pytest.raises(ValueError, match="schema version"):
        DemoDataset.load(p)


# --------------------------------------------------------------- no leakage
@pytest.mark.slow
def test_stored_observations_match_a_live_env():
    """SECTION 24. Replays a generated episode against a fresh env and asserts the
    stored observations are byte-for-byte what the env emitted -- so nothing the
    planner knows (its cost-to-go, its waypoints, the box geometry) has leaked
    into the policy's inputs.
    """
    gym = pytest.importorskip("gymnasium")
    pytest.importorskip("gymnasium_robotics")
    import gymnasium_robotics  # noqa: F401

    gym.register_envs(gymnasium_robotics)

    from envs.adapters import adapt_observations
    from envs.continuous_constraints import _wall_boxes
    from envs.planner import MazePlanner, PlannerPolicy
    import scripts.gen_demos as gd

    env = adapt_observations(gym.make("PointMaze_UMaze-v3", continuing_task=False))
    maze = env.unwrapped.maze
    pol = PlannerPolicy(MazePlanner(maze))
    rows, rec = gd.rollout(
        env, maze, pol, np.zeros((0, 4)), _wall_boxes(maze),
        seed=11, ep_id=0, noise=0.0, rng=np.random.default_rng(0),
    )
    env.close()

    replay = adapt_observations(gym.make("PointMaze_UMaze-v3", continuing_task=False))
    obs, _ = replay.reset(seed=11)
    for r in rows:
        np.testing.assert_allclose(r["obs"], obs, atol=1e-6, err_msg="stored obs != env obs")
        obs, _rew, term, trunc, _i = replay.step(r["action"])
        np.testing.assert_allclose(r["next_obs"], obs, atol=1e-6, err_msg="stored next_obs != env obs")
    assert term or trunc
    replay.close()


@pytest.mark.slow
def test_generated_labels_agree_with_the_recorded_costs():
    """A label must describe what happened, not the mode that was requested."""
    gym = pytest.importorskip("gymnasium")
    pytest.importorskip("gymnasium_robotics")
    import scripts.gen_demos as gd

    args = gd.argparse.Namespace(
        env_id=None, config="configs/pointmaze_c_wedge.yaml", episodes=12,
        mode="blind", noise=0.0, speed=10.0, clearance_weight=4.0, seed=5,
        out=None, notes="", verbose=False,
    )
    ds = gd.generate(args)
    for e in ds.episodes:
        if e.label == "A":
            assert e.success and e.total_cost == 0.0 and not e.unavoidable
        elif e.label == "B":
            assert e.total_cost > 0.0
    # per-transition success must be the episode's outcome, broadcast
    for e in ds.episodes:
        m = ds.columns["episode_id"] == e.episode_id
        assert set(np.unique(ds.columns["success"][m]).tolist()) == {e.success}
