"""Pin the gymnasium 1.3 vector-API contract that this project depends on.

This file exists because of a specific, expensive failure: cleanrl's PPO on
gymnasium 1.3 silently logged no episodic return at all, and trained on a fake
transition after every episode. Nothing crashed. See reference/README.md.

If a future `uv pip install -U gymnasium` changes any of these behaviours, these
tests fail loudly instead of the next training run quietly producing garbage.
"""

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.vector import AutoresetMode

from envs.grid_nav import GridNavConfig, GridNavEnv

NUM_ENVS = 4


def make_vec(mode=AutoresetMode.SAME_STEP, max_steps=3, wrap_stats=True):
    cfg = GridNavConfig(size=5, max_steps=max_steps)
    envs = gym.vector.SyncVectorEnv(
        [lambda: GridNavEnv(cfg=cfg) for _ in range(NUM_ENVS)],
        autoreset_mode=mode,
    )
    if wrap_stats:
        envs = gym.wrappers.vector.RecordEpisodeStatistics(envs)
    return envs


def test_same_step_mode_is_active():
    envs = make_vec()
    assert envs.metadata["autoreset_mode"] is AutoresetMode.SAME_STEP


def test_gymnasium_default_is_still_next_step():
    """Documents WHY we pass autoreset_mode explicitly. If this ever flips back
    to SAME_STEP upstream, the explicit argument becomes redundant (harmless),
    but we want to notice."""
    envs = gym.vector.SyncVectorEnv([lambda: GridNavEnv() for _ in range(2)])
    assert envs.metadata["autoreset_mode"] is AutoresetMode.NEXT_STEP


def test_final_obs_present_and_is_the_pre_reset_observation():
    """Truncation bootstrapping in ppo/buffer.py reads infos["final_obs"].
    It exists ONLY under SAME_STEP, is dtype=object, and entry i is valid only
    where infos["_final_obs"][i] is True."""
    envs = make_vec(max_steps=3)
    envs.reset(seed=0)
    for _ in range(3):
        obs, _, terminated, truncated, infos = envs.step(np.zeros(NUM_ENVS, dtype=np.int64))

    assert truncated.any(), "expected truncation after max_steps"
    assert "final_obs" in infos, "final_obs missing -- are we really in SAME_STEP?"
    assert "_final_obs" in infos

    idx = np.flatnonzero(truncated & ~terminated)
    assert idx.size > 0
    assert infos["_final_obs"][idx].all()

    for i in idx:
        final = np.asarray(infos["final_obs"][i], dtype=np.float32)
        assert final.shape == (50,)
        # The returned obs is a FRESH episode; final_obs is the cut-off state.
        # Agent position is the argmax of plane 0.
        assert final.reshape(2, 5, 5)[0].sum() == pytest.approx(1.0)
        assert obs[i].reshape(2, 5, 5)[0].sum() == pytest.approx(1.0)


def test_episode_stats_are_a_dict_of_arrays_with_a_mask():
    """THE assertion whose absence caused the silent failure. The vector
    RecordEpisodeStatistics wrapper gives a clean top-level infos["episode"];
    cleanrl's per-env wrapper buries it under final_info instead."""
    envs = make_vec(max_steps=3)
    envs.reset(seed=0)
    for _ in range(3):
        _, _, _, _, infos = envs.step(np.zeros(NUM_ENVS, dtype=np.int64))

    assert "episode" in infos, "no top-level episode stats -- nothing would be logged"
    assert "_episode" in infos
    ep, mask = infos["episode"], infos["_episode"]
    assert isinstance(ep, dict)
    assert isinstance(ep["r"], np.ndarray)
    assert isinstance(ep["l"], np.ndarray)
    assert mask.dtype == np.bool_
    assert mask.shape == (NUM_ENVS,)
    assert ep["r"][mask].shape == (int(mask.sum()),)
    assert mask.sum() > 0


def test_cleanrl_0_29_logging_pattern_would_find_nothing():
    """Guards the exact bug. In 0.29 infos["final_info"] was a list of dicts, so
    `for info in infos["final_info"]: if info and "episode" in info` worked.
    In 1.3 it is a dict of arrays and that loop iterates over KEYS, finding
    nothing. If this test ever fails, upstream reverted and the patch in
    reference/ppo_cleanrl_ref.py can be reconsidered."""
    envs = make_vec(max_steps=3, wrap_stats=False)
    envs = gym.vector.SyncVectorEnv(
        [lambda: gym.wrappers.RecordEpisodeStatistics(GridNavEnv(cfg=GridNavConfig(max_steps=3)))
         for _ in range(NUM_ENVS)],
        autoreset_mode=AutoresetMode.SAME_STEP,
    )
    envs.reset(seed=0)
    for _ in range(3):
        _, _, _, _, infos = envs.step(np.zeros(NUM_ENVS, dtype=np.int64))

    assert "final_info" in infos
    logged = [
        info
        for info in infos["final_info"]
        if isinstance(info, dict) and "episode" in info
    ]
    assert logged == [], "0.29-style iteration unexpectedly worked"

    # ...whereas the patched 1.3 access path does find the data.
    assert "episode" in infos["final_info"]
    assert infos["final_info"]["episode"]["_r"].any()


def test_no_dummy_transitions_under_same_step():
    """The NEXT_STEP signature is a step with reward==0 and terminated==False
    immediately after that sub-env ended. Under SAME_STEP it must never appear.

    GridNav always pays step_penalty, so reward is never exactly 0 on a real
    transition -- which makes the fake step easy to detect.
    """
    envs = make_vec(max_steps=4)
    envs.reset(seed=0)
    ended = np.zeros(NUM_ENVS, dtype=bool)
    for _ in range(20):
        _, reward, terminated, truncated, _ = envs.step(
            np.zeros(NUM_ENVS, dtype=np.int64)
        )
        fake = ended & (reward == 0.0) & ~terminated
        assert not fake.any(), f"dummy transition detected in envs {np.flatnonzero(fake)}"
        ended = terminated | truncated


def test_next_step_mode_does_produce_dummy_transitions():
    """The positive control for the test above: proves the detector works, and
    documents exactly what we are avoiding by passing SAME_STEP."""
    envs = make_vec(mode=AutoresetMode.NEXT_STEP, max_steps=4, wrap_stats=False)
    envs.reset(seed=0)
    ended = np.zeros(NUM_ENVS, dtype=bool)
    seen = False
    for _ in range(20):
        _, reward, terminated, truncated, _ = envs.step(
            np.zeros(NUM_ENVS, dtype=np.int64)
        )
        seen |= bool((ended & (reward == 0.0) & ~terminated).any())
        ended = terminated | truncated
    assert seen, "NEXT_STEP unexpectedly produced no dummy transitions"


def test_adapter_makes_a_foreign_env_mlp_ready():
    """Portability guard: ppo/train.py must work on envs other than GridNav."""
    from envs.adapters import adapt_observations

    env = adapt_observations(gym.make("FrozenLake-v1"))
    obs, _ = env.reset(seed=0)
    assert obs.shape == (16,)
    assert obs.dtype == np.float32
    assert obs.sum() == pytest.approx(1.0), "Discrete should become one-hot"

    # ...and is a genuine no-op where it is not needed.
    grid = GridNavEnv()
    assert adapt_observations(grid) is grid
