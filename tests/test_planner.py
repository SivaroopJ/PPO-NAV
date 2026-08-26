"""Specification for the geometric demonstrator (`envs/planner.py`).

Week 3 Phase 1. These tests are the contract the BC dataset generator relies on:
if the planner silently stops being near-optimal or constraint-aware, every
downstream demonstration is quietly poisoned and the BC result becomes
uninterpretable. Two of them (`test_flat_observation_layout_is_as_assumed`,
`test_forbidden_boxes_enter_the_clearance_preference`) pin bugs that were actually
hit during implementation.
"""

from __future__ import annotations

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")
pytest.importorskip("gymnasium_robotics")

from envs.adapters import adapt_observations  # noqa: E402
from envs.continuous_constraints import (  # noqa: E402
    ContinuousConstraintConfig,
    ContinuousConstraintWrapper,
    inside_any,
    resolve_boxes,
)
from envs.planner import (  # noqa: E402
    ControllerConfig,
    MazePlanner,
    PlannerConfig,
    PlannerPolicy,
)

UMAZE = "PointMaze_UMaze-v3"
WEDGE = [[-0.50, 0.00, 2.70, 1.70]]  # configs/pointmaze_c_wedge.yaml


@pytest.fixture(scope="module")
def maze():
    import gymnasium_robotics  # noqa: F401

    gym.register_envs(gymnasium_robotics)
    env = gym.make(UMAZE, continuing_task=False)
    yield env.unwrapped.maze
    env.close()


def _env(constraint_boxes=None):
    import gymnasium_robotics  # noqa: F401

    gym.register_envs(gymnasium_robotics)
    base = gym.make(UMAZE, continuing_task=False)
    if constraint_boxes is None:
        return adapt_observations(base), base.unwrapped.maze, np.zeros((0, 4))
    cfg = ContinuousConstraintConfig(kind="static", boxes=constraint_boxes, penalty=-1.0)
    boxes = resolve_boxes(cfg, base.unwrapped.maze)
    return adapt_observations(ContinuousConstraintWrapper(base, cfg)), base.unwrapped.maze, boxes


# --------------------------------------------------------------- observations
def test_flat_observation_layout_is_as_assumed():
    """PINS A BUG THAT WAS HIT. gymnasium's `flatten` walks a Dict space in SORTED
    KEY ORDER -- achieved_goal, desired_goal, observation -- not in the order the
    env lists them. Reading the intuitive [x, y, vx, vy, gx, gy] instead makes
    obs[4:6] the position while the code believes it is the goal, so the
    controller thinks it has already arrived and commands nothing. The episode
    merely times out, with no exception anywhere.
    """
    import gymnasium_robotics  # noqa: F401

    gym.register_envs(gymnasium_robotics)
    raw_env = gym.make(UMAZE, continuing_task=False)
    flat_env = adapt_observations(gym.make(UMAZE, continuing_task=False))
    raw, _ = raw_env.reset(seed=0)
    obs, _ = flat_env.reset(seed=0)

    assert obs.shape == (8,), "PointMaze flattens to 8 dims, not 6"
    # sorted key order: achieved_goal, desired_goal, observation
    np.testing.assert_allclose(obs[PlannerPolicy.POS], raw["achieved_goal"], atol=1e-6)
    np.testing.assert_allclose(obs[PlannerPolicy.GOAL], raw["desired_goal"], atol=1e-6)
    np.testing.assert_allclose(obs[PlannerPolicy.VEL], raw["observation"][2:4], atol=1e-6)
    # position appears twice -- as achieved_goal and inside observation
    np.testing.assert_allclose(obs[PlannerPolicy.POS], obs[4:6], atol=1e-6)
    raw_env.close()
    flat_env.close()


# ------------------------------------------------------------------- planning
def test_cost_to_go_is_finite_exactly_on_the_free_reachable_set(maze):
    pl = MazePlanner(maze)
    goal = np.asarray(maze.unique_goal_locations[0], float)
    field = pl.cost_to_go(goal)
    assert np.isfinite(field[pl.free]).all(), "every free cell of a connected maze is reachable"
    assert not np.isfinite(field[~pl.free]).any(), "no unreachable cell may carry a finite cost"


def test_field_is_cached_per_goal(maze):
    pl = MazePlanner(maze)
    g = np.asarray(maze.unique_goal_locations[0], float)
    a = pl.cost_to_go(g)
    b = pl.cost_to_go(g.copy())
    assert a is b, "same goal must hit the cache, not recompute"
    assert len(pl._cache) == 1


def test_waypoints_reach_the_goal_and_stay_free(maze):
    pl = MazePlanner(maze)
    start = np.asarray(maze.unique_reset_locations[0], float)
    goal = np.asarray(maze.unique_goal_locations[-1], float)
    w = pl.waypoints(start, goal)
    assert w is not None and len(w) > 1
    assert np.linalg.norm(w[-1] - goal) <= pl.cfg.goal_radius + 1e-6
    for p in w:
        r, c = pl.to_cell(p)
        assert pl.free[r, c], "a planned waypoint left the free set"


def test_clearance_weight_actually_buys_clearance(maze):
    """The whole point of the cost term: with it off the planner takes a plain
    shortest path and grazes; with it on it centres itself in the corridor."""
    start = np.asarray(maze.unique_reset_locations[0], float)
    goal = np.asarray(maze.unique_goal_locations[-1], float)

    def median_clearance(weight):
        pl = MazePlanner(maze, cfg=PlannerConfig(clearance_weight=weight))
        w = pl.waypoints(start, goal)
        return float(np.median([pl.wall_clearance[pl.to_cell(p)] for p in w]))

    assert median_clearance(4.0) > median_clearance(0.0) + 0.05


def test_unreachable_goal_returns_none(maze):
    """Seal the corridor with a forbidden box that spans it and there is no
    zero-cost route; the planner must say so rather than return a path through it."""
    seal = np.array([[-10.0, -0.6, 10.0, 0.6]])  # full-width band across the maze
    pl = MazePlanner(maze, boxes=seal)
    start = np.asarray(maze.unique_reset_locations[0], float)
    goal = np.asarray(maze.unique_goal_locations[-1], float)
    if pl.reachable(start, goal):
        pytest.skip("this maze/geometry pair is still connected; nothing to assert")
    assert pl.waypoints(start, goal) is None


# ---------------------------------------------------------------- constraints
def test_planned_path_never_enters_a_forbidden_region(maze):
    boxes = resolve_boxes(
        ContinuousConstraintConfig(kind="static", boxes=WEDGE), maze
    )
    pl = MazePlanner(maze, boxes=boxes)
    for s in maze.unique_reset_locations:
        for g in maze.unique_goal_locations:
            s, g = np.asarray(s, float), np.asarray(g, float)
            if np.allclose(s, g):
                continue
            w = pl.waypoints(s, g)
            if w is None:
                continue
            assert not any(inside_any(p, boxes) for p in w), (
                f"planned path from {s.tolist()} to {g.tolist()} enters a forbidden box"
            )


def test_forbidden_boxes_enter_the_clearance_preference(maze):
    """PINS A BUG THAT WAS HIT. Forbidden boxes were excluded from `free` but not
    from the clearance term, so paths ran flush along a forbidden boundary: every
    waypoint legal (0/1420 inside), yet 6.5 cost per episode once tracked, because
    p95 tracking error is 0.15 and the path left no margin.
    """
    boxes = resolve_boxes(
        ContinuousConstraintConfig(kind="static", boxes=WEDGE), maze
    )
    pl = MazePlanner(maze, boxes=boxes)
    inside_box = ~pl.free & (pl.wall_clearance >= pl.cfg.ball_radius)
    if not inside_box.any():
        pytest.skip("geometry produced no box-only region")
    # the combined field must be strictly tighter than the wall-only one somewhere
    assert (pl.clearance < pl.wall_clearance).any()


# ----------------------------------------------------------------- controller
def test_action_shape_and_bounds(maze):
    pl = MazePlanner(maze)
    pol = PlannerPolicy(pl)
    env, _, _ = _env()
    obs, _ = env.reset(seed=0)
    a = pol.act(obs)
    assert a.shape == (2,) and a.dtype == np.float32
    assert np.all(np.abs(a) <= 1.0), "action must respect the Box(-1, 1) action space"
    env.close()


def test_controller_is_deterministic(maze):
    pl = MazePlanner(maze)
    env, _, _ = _env()
    obs, _ = env.reset(seed=3)
    a = PlannerPolicy(pl); a.reset()
    b = PlannerPolicy(pl); b.reset()
    np.testing.assert_array_equal(a.act(obs), b.act(obs))
    env.close()


@pytest.mark.slow
def test_planner_solves_umaze():
    """The headline property. Both PPO implementations plateau on the larger maps;
    the demonstrator must not."""
    env, maze_, _ = _env()
    pol = PlannerPolicy(MazePlanner(maze_))
    ok = 0
    for ep in range(10):
        obs, _ = env.reset(seed=500 + ep)
        pol.reset()
        term = trunc = False
        while not (term or trunc):
            obs, _r, term, trunc, _i = env.step(pol.act(obs))
        ok += int(term)
    assert ok == 10, f"planner solved only {ok}/10 UMaze episodes"
    env.close()


@pytest.mark.slow
def test_constraint_aware_planner_pays_no_cost_when_it_starts_legally():
    """The property the BC dataset depends on: Dataset A must be genuinely
    constraint-satisfying, not merely successful.

    Conditioned on starting OUTSIDE the region, and that caveat is not a
    convenience -- it is a measured property of the environment. PointMaze jitters
    both reset and goal by up to `position_noise_range` = 0.25 about the cell
    centre, while `ContinuousConstraintWrapper._validate_layout` only checks the
    centres. On the wedge geometry 16.2% of resets therefore begin inside the
    region and 12.2% of goals lie inside one, so a floor of unavoidable cost
    exists that NO policy can beat. Asserting total cost == 0 would be asserting
    something false about the task rather than about the planner.
    """
    env, maze_, boxes = _env(WEDGE)
    pol = PlannerPolicy(MazePlanner(maze_, boxes=boxes))
    checked = 0
    for ep in range(25):
        obs, _ = env.reset(seed=700 + ep)
        if inside_any(obs[PlannerPolicy.POS], boxes):
            continue  # unavoidable-cost episode; excluded from Dataset A too
        checked += 1
        pol.reset()
        total = 0.0
        term = trunc = False
        while not (term or trunc):
            obs, _r, term, trunc, info = env.step(pol.act(obs))
            total += float(info.get("cost", 0.0))
        assert total == 0.0, f"seed {700 + ep}: legal start still incurred {total} cost"
    assert checked >= 15, "too few legal-start episodes to be a meaningful check"
    env.close()
