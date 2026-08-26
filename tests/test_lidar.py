"""The Track B wall-ranging observation.

The failure this module could have that would be worst is not "the numbers are slightly
off" -- it is reporting CLEAR where there is a wall, because that looks exactly like a
valid observation and would silently make the whole track meaningless. So the first group
tests agreement with brute force, and the second tests the two ways this repo has already
produced a silent all-clear.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from envs.lidar import LidarConfig, cast_rays, ray_angles  # noqa: E402

R = 0.1


def _cfg(**kw):
    return LidarConfig(**{"enabled": True, "n_rays": 16, "max_range": 2.0,
                          "agent_radius": R, **kw})


def _brute(p, ang, boxes, cfg, n=40000):
    """March a point along the ray and stop at the first sample inside the swept region.

    Deliberately dumb and independent of `cast_rays`' geometry: it asks only "is this
    point within `agent_radius` of a box", which is the definition the collision model
    uses, rather than reimplementing the slab/circle algebra the thing under test uses.
    """
    ts = np.linspace(0, cfg.max_range, n)
    d = np.array([np.cos(ang), np.sin(ang)])
    for t in ts:
        q = p + t * d
        for x0, y0, x1, y1 in boxes:
            cx = min(max(q[0], x0), x1)
            cy = min(max(q[1], y0), y1)
            if (q[0] - cx) ** 2 + (q[1] - cy) ** 2 <= cfg.agent_radius ** 2:
                return t
    return None


# ------------------------------------------------------- 1. agreement with brute force
@pytest.mark.parametrize("seed", range(6))
def test_rays_agree_with_a_brute_force_sweep(seed):
    rng = np.random.default_rng(seed)
    boxes = np.array([[rng.uniform(-3, 1), rng.uniform(-3, 1), 0, 0] for _ in range(4)])
    boxes[:, 2] = boxes[:, 0] + rng.uniform(0.4, 1.5, 4)
    boxes[:, 3] = boxes[:, 1] + rng.uniform(0.4, 1.5, 4)
    cfg = _cfg(n_rays=12)
    p = np.array([3.0, 3.0])
    got = cast_rays(p, boxes, cfg)
    ang = ray_angles(cfg, p, p)
    for i in range(cfg.n_rays):
        want = _brute(p, ang[i], boxes, cfg)
        want_n = cfg.no_hit if want is None else want / cfg.max_range
        # The brute-force march has a step of max_range/n, so it can only be LATE by one
        # step; a tolerance of a few steps is the right comparison.
        assert abs(float(got[i]) - want_n) < 4e-3, (
            f"ray {i} at {ang[i]:.3f} rad: got {got[i]:.4f}, brute {want_n:.4f}"
        )


def test_a_ray_fired_straight_at_a_face_returns_the_analytic_distance():
    """The one case with a closed-form answer: face at x = 1.5, ball radius 0.1, so the
    centre can advance exactly 1.4."""
    boxes = np.array([[1.5, -0.5, 2.5, 0.5]])
    cfg = _cfg(n_rays=4)
    d = cast_rays([0.0, 0.0], boxes, cfg)
    assert d[0] * cfg.max_range == pytest.approx(1.4, abs=1e-9)
    assert d[1] == d[2] == d[3] == cfg.no_hit


def test_the_corner_is_a_quarter_disc_not_an_inflated_rectangle():
    """The whole reason `cast_rays` tests circles as well as slabs.

    Inflating the AABB by r and casting against that over-reports the obstacle at the
    corners by up to r*(sqrt(2)-1) ~= 0.041 world units -- i.e. it claims the ball is
    blocked while the physics would let it through, exactly at the corners where contacts
    actually happen. Firing diagonally at a box corner separates the two: the correct
    answer is the distance to the corner CIRCLE, which is strictly further than the
    distance to the inflated rectangle's corner.
    """
    boxes = np.array([[1.0, 1.0, 2.0, 2.0]])
    cfg = _cfg(n_rays=8, max_range=4.0)          # ray 1 is exactly 45 degrees
    d = cast_rays([0.0, 0.0], boxes, cfg)[1] * cfg.max_range

    corner = np.array([1.0, 1.0])
    exact = np.linalg.norm(corner) - R           # circle of radius R about the corner
    inflated_rect = (1.0 - R) * np.sqrt(2.0)     # hitting the inflated box's corner

    assert d == pytest.approx(exact, abs=1e-6)
    assert exact > inflated_rect                 # the shortcut would have under-reported
    assert exact - inflated_rect > 0.03          # ...by a margin that matters at r = 0.1


def test_contact_reads_as_zero_rather_than_wrapping_around():
    """When the ball is already touching, the ray origin is inside the swept region. The
    honest reading is 0 -- not the distance to the far side, which is what taking the
    positive root unconditionally would give."""
    boxes = np.array([[1.0, -1.0, 2.0, 1.0]])
    cfg = _cfg(n_rays=4)
    d = cast_rays([0.95, 0.0], boxes, cfg)       # centre 0.05 from the face, r = 0.1
    assert d[0] == 0.0


def test_no_wall_in_range_reads_as_clear():
    cfg = _cfg(n_rays=8, max_range=1.0)
    d = cast_rays([0.0, 0.0], np.array([[50.0, 50.0, 51.0, 51.0]]), cfg)
    assert np.all(d == cfg.no_hit)


def test_readings_are_normalised_and_bounded():
    rng = np.random.default_rng(0)
    boxes = np.array([[-1, -1, 1, 1], [2, 2, 3, 4], [-4, 1, -2, 2]], float)
    cfg = _cfg(n_rays=16)
    for _ in range(50):
        p = rng.uniform(-5, 5, 2)
        d = cast_rays(p, boxes, cfg)
        assert d.shape == (16,) and d.dtype == np.float32
        assert np.all(d >= 0.0) and np.all(d <= 1.0)


# --------------------------------------------------------------------- 2. the frames
def test_goal_frame_rotates_with_the_goal_and_world_frame_does_not():
    """Under `frame='goal'` ray 0 points at the goal, so the same wall in the same place
    relative to the intended direction of travel produces the same feature regardless of
    compass bearing. That is the property that could make it transfer."""
    boxes = np.array([[1.5, -0.5, 2.5, 0.5], [-2.5, -0.5, -1.5, 0.5]])
    w = _cfg(n_rays=4, frame="world")
    g = _cfg(n_rays=4, frame="goal")
    east = cast_rays([0.0, 0.0], boxes, w)
    assert cast_rays([0.0, 0.0], boxes, g, goal=[5.0, 0.0])[0] == east[0]
    # Aiming west, ray 0 should now read what the WEST world ray read.
    assert cast_rays([0.0, 0.0], boxes, g, goal=[-5.0, 0.0])[0] == pytest.approx(east[2])


def test_goal_frame_falls_back_rather_than_emitting_nan_on_the_goal():
    cfg = _cfg(n_rays=4, frame="goal")
    d = cast_rays([1.0, 1.0], np.array([[3.0, 0.5, 4.0, 1.5]]), cfg, goal=[1.0, 1.0])
    assert np.all(np.isfinite(d))


# ------------------------------------------- 3. the two known silent-all-clear failures
def test_wall_boxes_sees_walls_through_the_rg_markers():
    """A maze_map mixing ints with "r"/"g" becomes a STRING array under a plain
    np.asarray, `grid[r, c] == 1` is False everywhere, and the maze reads as EMPTY. That
    bug already cost this repo a silently-Euclidean "geodesic"; here it would make the
    lidar report clear in every direction."""
    import gymnasium as gym
    import gymnasium_robotics  # noqa: F401

    from envs.continuous_constraints import _wall_boxes
    from ppo_sr.mazes import maze_map

    gym.register_envs(gymnasium_robotics)
    env = gym.make("PointMaze_Large-v3", maze_map=maze_map("hard"), continuing_task=False)
    boxes = _wall_boxes(env.unwrapped.maze)
    env.close()
    assert len(boxes) > 20, f"expected the border plus interior walls, got {len(boxes)}"


def test_the_wrapper_refuses_a_maze_with_no_walls():
    """Rather than emitting an all-clear observation that looks perfectly valid."""
    import gymnasium as gym

    from envs.lidar import LidarObservationWrapper

    class _Fake(gym.Env):
        observation_space = gym.spaces.Dict({
            "observation": gym.spaces.Box(-1, 1, (4,)),
            "achieved_goal": gym.spaces.Box(-1, 1, (2,)),
            "desired_goal": gym.spaces.Box(-1, 1, (2,)),
        })
        action_space = gym.spaces.Box(-1, 1, (2,))

        class unwrapped_maze:
            maze_map = [[0, 0], [0, 0]]
            maze_size_scaling = 1.0

    f = _Fake()
    f.unwrapped.maze = _Fake.unwrapped_maze()
    with pytest.raises(ValueError, match="no walls"):
        LidarObservationWrapper(f, _cfg())


# --------------------------------------------------------------- 4. the observation
def test_disabled_leaves_the_observation_space_untouched():
    """`enabled: false` must mean the wrapper is never constructed, so every Track A run
    is byte-identical to before this module existed."""
    assert LidarConfig(enabled=False, n_rays=16).n_obs == 0
    assert LidarConfig(enabled=True, n_rays=16).n_obs == 16


def test_rays_are_appended_after_the_8_float_prefix():
    """gymnasium flattens a Dict in SORTED KEY ORDER, so the rays must extend
    `observation` rather than become a new key -- otherwise everything after
    `achieved_goal` shifts and every 8-dim slice in the codebase silently breaks."""
    import gymnasium as gym
    import gymnasium_robotics  # noqa: F401

    from envs.adapters import adapt_observations
    from envs.lidar import LidarObservationWrapper
    from ppo_sr.mazes import maze_map

    gym.register_envs(gymnasium_robotics)
    cfg = _cfg(n_rays=16)
    base = gym.make("PointMaze_Large-v3", maze_map=maze_map("hard"), continuing_task=False)
    plain = adapt_observations(base)
    o_plain, _ = plain.reset(seed=3)

    base2 = gym.make("PointMaze_Large-v3", maze_map=maze_map("hard"), continuing_task=False)
    lid = adapt_observations(LidarObservationWrapper(base2, cfg))
    o_lid, _ = lid.reset(seed=3)

    assert o_plain.shape == (8,)
    assert o_lid.shape == (8 + 16,)
    np.testing.assert_allclose(o_lid[:8], o_plain, rtol=0, atol=0)
    assert np.all(o_lid[8:] >= 0) and np.all(o_lid[8:] <= 1)
    plain.close(); lid.close()


def test_the_planner_still_works_under_the_extended_observation():
    """The payoff of appending rather than inserting: PlannerPolicy reads obs[0:2],
    obs[2:4], obs[6:8], so Track B needs no new demonstrator."""
    import gymnasium as gym
    import gymnasium_robotics  # noqa: F401

    from envs.adapters import adapt_observations
    from envs.lidar import LidarObservationWrapper
    from envs.planner import ControllerConfig, MazePlanner, PlannerConfig, PlannerPolicy
    from ppo_sr.mazes import maze_map

    gym.register_envs(gymnasium_robotics)
    base = gym.make("PointMaze_Large-v3", maze_map=maze_map("hard"),
                    continuing_task=False, max_episode_steps=250)
    env = adapt_observations(LidarObservationWrapper(base, _cfg()))
    u = env.unwrapped
    pol = PlannerPolicy(MazePlanner(u.maze, boxes=None,
                                    cfg=PlannerConfig(prefer_clearance=0.45)),
                        ControllerConfig(speed=10.0))
    obs, _ = env.reset(seed=11)
    pol.reset()
    while True:
        obs, _r, term, trunc, _ = env.step(np.asarray(pol.act(obs), np.float32))
        if term or trunc:
            break
    d = np.linalg.norm(u.data.qpos[:2] - np.asarray(u.goal, float))
    env.close()
    assert d <= 0.45, f"planner failed under the lidar observation (d={d:.3f})"


def test_config_rejects_nonsense():
    for kw in ({"n_rays": 0}, {"frame": "body"}, {"max_range": 0.0},
               {"agent_radius": -0.1}):
        with pytest.raises(ValueError):
            _cfg(**kw).validate()
