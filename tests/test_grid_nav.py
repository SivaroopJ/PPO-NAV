"""Tests for GridNavEnv. These must be green before any training run.

The point of this file: when your PPO doesn't learn on GridNav, you want to be
able to rule out the environment in one command. `make test-env`.
"""

import warnings

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from envs.grid_nav import MOVES, GridNavConfig, GridNavEnv

from .conftest import make_env_at


def test_gymnasium_env_checker():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_env(GridNavEnv(render_mode="rgb_array"), skip_render_check=False)


def test_sb3_env_checker():
    """SB3 is the oracle used in scripts/train_sb3.py -- catch its gripes early."""
    from stable_baselines3.common.env_checker import check_env as sb3_check_env

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sb3_check_env(GridNavEnv())


def test_registration():
    env = gym.make("GridNav-v0", size=8)
    assert env.unwrapped.cfg.size == 8
    assert env.observation_space.shape == (2 * 8 * 8,)


# ------------------------------------------------------------------ observation


def test_obs_encoding():
    env = make_env_at((0, 0), (4, 4))
    obs, _ = env.reset(seed=0, options={"agent": (0, 0), "goal": (4, 4)})
    assert obs.shape == (50,)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert obs.sum() == pytest.approx(2.0), "exactly two one-hot cells set"
    planes = obs.reshape(2, 5, 5)
    assert planes[0, 0, 0] == 1.0, "agent plane"
    assert planes[1, 4, 4] == 1.0, "goal plane"


def test_obs_is_not_aliased():
    """reshape(-1) returns a VIEW of the internal buffer. Without the .copy() in
    _get_obs, every observation stored in a rollout buffer would silently mutate."""
    env = make_env_at((0, 0), (4, 4))
    first, _ = env.reset(seed=0, options={"agent": (0, 0), "goal": (4, 4)})
    snapshot = first.copy()
    second = env.step(3)[0]
    assert not np.shares_memory(first, second)
    np.testing.assert_array_equal(first, snapshot, "the earlier obs was mutated in place")


def test_plane_layout_extends_with_config():
    env = GridNavEnv(cfg=GridNavConfig(size=5, n_walls=2, n_hazards=1, n_reward_tiles=1))
    assert env.plane_names == ["agent", "goal", "walls", "hazards", "reward_tiles"]
    obs, _ = env.reset(seed=0)
    assert obs.shape == (5 * 5 * 5,)
    assert env.observation_space.contains(obs)


# ---------------------------------------------------------------------- dynamics


@pytest.mark.parametrize(
    "action,expected",
    [(0, (1, 2)), (1, (3, 2)), (2, (2, 1)), (3, (2, 3))],
    ids=["up", "down", "left", "right"],
)
def test_action_semantics(action, expected):
    """Row 0 is the TOP row, so action 0 (up) decreases the row index."""
    env = make_env_at((2, 2), (0, 4))
    env.step(action)
    assert tuple(env._agent) == expected


def test_boundary_is_noop_not_slide():
    env = make_env_at((0, 0), (4, 4))
    for action in (0, 2):  # up and left, both off the edge
        _, reward, terminated, _, _ = env.step(action)
        assert tuple(env._agent) == (0, 0), "must stay put, not slide along the edge"
        assert reward == pytest.approx(env.cfg.step_penalty)
        assert not terminated


def test_wall_blocks_movement():
    env = GridNavEnv(cfg=GridNavConfig(size=5, n_walls=1, wall_bump_penalty=-0.05))
    env.reset(seed=0, options={"agent": (2, 2), "goal": (0, 0), "walls": [(2, 3)]})
    _, reward, _, _, _ = env.step(3)  # right, into the wall
    assert tuple(env._agent) == (2, 2)
    assert reward == pytest.approx(env.cfg.step_penalty + (-0.05))


def test_reward_on_goal():
    env = make_env_at((0, 0), (0, 1))
    _, reward, terminated, truncated, info = env.step(3)
    assert reward == pytest.approx(0.99)  # +1.0 goal, -0.01 step
    assert terminated is True
    assert truncated is False
    assert info["is_success"] is True


def test_truncation_at_4x_size():
    env = make_env_at((0, 0), (4, 4))
    assert env.max_steps == 20
    for step in range(1, 21):
        _, _, terminated, truncated, _ = env.step(0)  # up from row 0 == no-op
        assert not terminated
        assert truncated == (step == 20), f"truncated fired at the wrong step ({step})"


@pytest.mark.parametrize("size", [5, 8, 12])
def test_max_steps_scales_with_size(size):
    assert GridNavEnv(cfg=GridNavConfig(size=size)).max_steps == 4 * size


def test_hazard_terminates_and_reports_cost():
    cfg = GridNavConfig(size=5, n_hazards=1, hazard_reward=-1.0, hazard_terminates=True)
    env = GridNavEnv(cfg=cfg)
    env.reset(seed=0, options={"agent": (2, 2), "goal": (0, 0), "hazards": [(2, 3)]})
    _, reward, terminated, _, info = env.step(3)
    assert terminated is True
    assert info["cost"] == 1.0
    assert reward == pytest.approx(-0.01 - 1.0)


def test_reward_tile_is_consumed_once():
    cfg = GridNavConfig(size=5, n_reward_tiles=1, reward_tile_value=0.25)
    env = GridNavEnv(cfg=cfg)
    env.reset(seed=0, options={"agent": (2, 2), "goal": (4, 4)})
    env._reward_tiles[:] = 0.0
    env._reward_tiles[2, 3] = 0.25
    _, first, _, _, _ = env.step(3)  # step onto the tile
    _, second, _, _, _ = env.step(2)  # step off
    _, third, _, _, _ = env.step(3)  # step back on -- must be empty now
    assert first == pytest.approx(-0.01 + 0.25)
    assert second == pytest.approx(-0.01)
    assert third == pytest.approx(-0.01), "reward tile paid out twice"


# ----------------------------------------------------------------------- seeding


def _rollout(seed, actions=(0, 1, 2, 3, 3, 1, 1, 2)):
    env = GridNavEnv()
    obs, _ = env.reset(seed=seed)
    frames, rewards, flags = [obs.copy()], [], []
    for a in actions:
        obs, r, term, trunc, _ = env.step(a)
        frames.append(obs.copy())
        rewards.append(r)
        flags.append((term, trunc))
    return np.concatenate(frames), rewards, flags


def test_same_seed_is_byte_identical():
    a, ra, fa = _rollout(123)
    b, rb, fb = _rollout(123)
    np.testing.assert_array_equal(a, b)
    assert ra == rb and fa == fb


def test_different_seeds_differ():
    assert not np.array_equal(_rollout(123)[0], _rollout(124)[0])


def test_uses_np_random_not_global():
    """Layouts must not depend on the global numpy RNG."""
    np.random.seed(0)
    first = _rollout(7)[0]
    np.random.seed(999)
    np.testing.assert_array_equal(first, _rollout(7)[0])


# ---------------------------------------------------------------------- shaping


def test_shaping_is_policy_invariant():
    """Potential-based shaping (Ng et al. 1999) is only policy-invariant if
    Phi(terminal) == 0. Forgetting that silently changes the optimal policy.

    Over an episode ending in TERMINATION, the shaping terms telescope to
    exactly -Phi(s_0), so shaped_return - unshaped_return == -Phi(s_0).
    """
    gamma = 1.0  # telescoping is exact without discounting
    actions = [1, 1, 3, 3]  # (0,0) -> (2,2) via down,down,right,right
    plain = GridNavEnv(cfg=GridNavConfig(size=5, shaping=False))
    shaped = GridNavEnv(cfg=GridNavConfig(size=5, shaping=True, shaping_gamma=gamma))

    totals = []
    for env in (plain, shaped):
        env.reset(seed=0, options={"agent": (0, 0), "goal": (2, 2)})
        total, terminated = 0.0, False
        for a in actions:
            _, r, terminated, _, _ = env.step(a)
            total += r
            if terminated:
                break
        assert terminated, "test setup must reach the goal"
        totals.append(total)

    phi_s0 = -4.0  # -manhattan((0,0), (2,2))
    assert totals[1] - totals[0] == pytest.approx(-phi_s0)


# ----------------------------------------------------------------------- render


def test_render_rgb_array():
    env = GridNavEnv(render_mode="rgb_array")
    env.reset(seed=0, options={"agent": (0, 0), "goal": (4, 4)})
    img = env.render()
    assert img.shape == (5 * 32, 5 * 32, 3)
    assert img.dtype == np.uint8
    np.testing.assert_array_equal(img[16, 16], (0, 90, 200))  # agent
    np.testing.assert_array_equal(img[4 * 32 + 16, 4 * 32 + 16], (60, 180, 75))  # goal


def test_render_ansi():
    env = GridNavEnv(render_mode="ansi")
    env.reset(seed=0, options={"agent": (0, 0), "goal": (4, 4)})
    out = env.render()
    assert out.splitlines()[0].startswith("A")
    assert out.splitlines()[4].endswith("G")


def test_render_fps_is_declared():
    """RecordVideo reads metadata["render_fps"]; without it recording fails."""
    assert GridNavEnv.metadata["render_fps"] == 6


# ------------------------------------------------------------- misc / validation


def test_invalid_action_rejected():
    env = make_env_at((0, 0), (4, 4))
    with pytest.raises(ValueError):
        env.step(len(MOVES))


def test_impossible_layout_fails_loudly():
    with pytest.raises(ValueError, match="do not fit"):
        GridNavConfig(size=2, n_walls=3)


def test_agent_never_starts_in_a_wall():
    cfg = GridNavConfig(size=5, n_walls=8)
    env = GridNavEnv(cfg=cfg)
    for seed in range(30):
        env.reset(seed=seed)
        assert not env._walls[tuple(env._agent)]
        assert not env._walls[tuple(env._goal)]
        assert not np.array_equal(env._agent, env._goal)


def test_hazard_death_is_not_a_success():
    """REGRESSION. `is_success` must mean "reached the goal", nothing else.

    The original code passed `terminated` to _get_info AFTER OR-ing the hazard
    termination into it, so every lava death was logged as a success. Nothing
    crashed and no test failed: it silently inflated the reported success rate
    from ~57% to ~92% on configs/gridnav_hazards.yaml, because `terminated` and
    "won" are only the same thing when nothing else can end an episode.
    """
    env = GridNavEnv(cfg=GridNavConfig(size=5, n_hazards=1, hazard_terminates=True))
    env.reset(seed=0, options={"agent": (0, 0), "goal": (4, 4), "hazards": [(1, 0)]})

    _, reward, terminated, truncated, info = env.step(1)  # MOVES[1] = down, onto lava

    assert terminated and not truncated
    assert info["cost"] == 1.0
    assert not info["is_success"], "stepping on lava was reported as a success"
    assert reward < 0


def test_goal_still_counts_as_a_success_with_hazards_enabled():
    """The other half of the regression: the fix must not zero out real wins."""
    env = GridNavEnv(cfg=GridNavConfig(size=5, n_hazards=1, hazard_terminates=True))
    env.reset(seed=0, options={"agent": (0, 0), "goal": (1, 0), "hazards": [(3, 3)]})

    _, reward, terminated, _, info = env.step(1)  # step onto the goal

    assert terminated and info["is_success"]
    assert info["cost"] == 0.0
    assert reward > 0


def test_random_baseline_sane():
    """A fast statistical smoke test. Catches a reward sign flip or a broken
    max_steps. Bounds are loose enough not to flake; the real measurement is
    `make baseline` (2000 episodes)."""
    env = GridNavEnv()
    env.action_space.seed(0)
    returns, successes = [], []
    for ep in range(300):
        env.reset(seed=ep)
        total, done = 0.0, False
        while not done:
            _, r, term, trunc, info = env.step(env.action_space.sample())
            total += r
            done = term or trunc
        returns.append(total)
        successes.append(info["is_success"])
    mean, rate = float(np.mean(returns)), float(np.mean(successes))
    assert 0.0 < mean < 0.5, f"random return {mean:.3f} outside the expected band"
    assert 0.15 < rate < 0.6, f"random success {rate:.3f} outside the expected band"
