"""`envs/continuous_constraints.py` -- Stage 1 of the continuous plan.

The tests are the specification. What they pin, in order of how expensive the bug
would be if it slipped through:

* the wrapper is INERT when off (the golden transition-stream invariant);
* a violation does not terminate -- that is what makes the constraint *soft*;
* cost is time-integrated, unlike GridNav's per-event cost;
* a layout that cannot be satisfied is rejected at construction, not thousands of
  episodes into a run;
* `goal_reward` scales the payout and nothing else.
"""

from __future__ import annotations

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")
pytest.importorskip("gymnasium_robotics")

from envs.continuous_constraints import (  # noqa: E402
    ContinuousConstraintConfig,
    ContinuousConstraintWrapper,
    inside_any,
    resolve_boxes,
    zero_cost_path_exists,
)

ENV_ID = "PointMaze_UMaze-v3"
CONNECTOR = [0.70, 0.00, 0.40, 1.00]   # left half of the U's connector corridor
HOTSPOT = [0.00, -0.675, 1.00, 0.35]   # the band the trained policy hugs
SEVER = [0.50, -1.00, 0.30, 1.20]      # cuts the lower corridor in two


def _raw():
    import gymnasium_robotics  # noqa: F401

    return gym.make(ENV_ID, continuing_task=False)


def _wrapped(**kw):
    cfg = ContinuousConstraintConfig(kind="static", boxes=[CONNECTOR], **kw)
    env = _raw()
    return ContinuousConstraintWrapper(env, cfg)


# --------------------------------------------------------------- config checks
def test_off_by_default():
    cfg = ContinuousConstraintConfig()
    assert cfg.kind == "none"
    assert cfg.enabled is False


def test_goal_reward_alone_counts_as_enabled():
    """Otherwise `make_env` would silently skip the wrapper and the payout would
    stay at 1.0 while the config claimed otherwise."""
    assert ContinuousConstraintConfig(goal_reward=10.0).enabled is True


@pytest.mark.parametrize(
    "kw",
    [
        dict(kind="bogus"),
        dict(kind="static"),  # no geometry
        dict(kind="static", boxes=[[0, 0, 0, 1]]),  # zero width
        dict(kind="static", boxes=[[0, 0, 1]]),  # wrong arity
        dict(kind="static", cells=[[1, 2, 0.0]]),  # fraction out of range
        dict(kind="static", cells=[[1, 2]]),  # wrong arity
        dict(kind="static", boxes=[CONNECTOR], violation="teleport"),
    ],
)
def test_bad_config_raises_at_construction(kw):
    with pytest.raises(ValueError):
        ContinuousConstraintConfig(**kw)


def test_validate_runs_again_after_post_construction_assignment():
    """Every programmatic caller and every test mutates a field after __init__;
    `Args.finalize` re-runs validate for exactly that reason."""
    cfg = ContinuousConstraintConfig()
    cfg.kind = "static"  # no geometry -- invalid, but __post_init__ already ran
    with pytest.raises(ValueError):
        cfg.validate()


# ------------------------------------------------------------------- geometry
def test_inside_any_boundaries():
    boxes = np.array([[0.5, -0.5, 0.9, 0.5]])
    assert inside_any([0.7, 0.0], boxes)
    assert inside_any([0.5, -0.5], boxes)      # closed on the boundary
    assert inside_any([0.9, 0.5], boxes)
    assert not inside_any([0.9001, 0.0], boxes)
    assert not inside_any([0.7, 0.51], boxes)


def test_inside_any_is_false_with_no_boxes():
    assert not inside_any([0.0, 0.0], np.empty((0, 4)))


def test_cells_convert_through_the_maze_frame():
    """A cell entry must land on that cell, not at an arbitrary offset."""
    env = _raw()
    env.reset(seed=0)
    maze = env.unwrapped.maze
    cfg = ContinuousConstraintConfig(kind="static", cells=[[2, 3, 0.5]])
    box = resolve_boxes(cfg, maze)[0]
    cx, cy = maze.cell_rowcol_to_xy(np.array([2, 3]))
    assert box[0] == pytest.approx(cx - 0.25)
    assert box[2] == pytest.approx(cx + 0.25)
    assert box[1] == pytest.approx(cy - 0.25)
    assert box[3] == pytest.approx(cy + 0.25)


# ----------------------------------------------------------------- validation
def test_box_centred_on_a_cell_is_rejected_because_it_swallows_a_goal():
    """The error that shaped the Stage 1 configs.

    Every free cell centre in PointMaze is also a goal/reset location, so a box
    centred on a cell forces a violation on the winning step of every episode
    with that goal. With `penalty_only` the task stays WINNABLE -- the agent just
    pays -- which is precisely why this must be rejected: an unavoidable constant
    cost makes "did it learn to avoid?" unanswerable.
    """
    cfg = ContinuousConstraintConfig(kind="static", cells=[[2, 3, 0.5]])
    with pytest.raises(ValueError, match="goal location"):
        ContinuousConstraintWrapper(_raw(), cfg)


def test_region_that_disconnects_the_maze_is_rejected():
    """UMaze's free cells form a PATH graph, so a full-width block severs it."""
    # Placed BETWEEN the goal locations at x=0 and x=1 in the lower corridor, so
    # it severs the path graph without swallowing a goal centre -- otherwise the
    # goal check fires first and this would not test what it claims to.
    cfg = ContinuousConstraintConfig(kind="static", boxes=[SEVER])
    with pytest.raises(ValueError, match="no zero-cost path"):
        ContinuousConstraintWrapper(_raw(), cfg)


def test_require_free_path_false_allows_a_severing_region_deliberately():
    cfg = ContinuousConstraintConfig(
        kind="static", boxes=[SEVER], require_free_path=False
    )
    ContinuousConstraintWrapper(_raw(), cfg)  # must not raise


def test_box_outside_the_maze_is_rejected():
    cfg = ContinuousConstraintConfig(kind="static", boxes=[[9.0, 9.0, 0.2, 0.2]])
    with pytest.raises(ValueError, match="outside the maze bounds"):
        ContinuousConstraintWrapper(_raw(), cfg)


def test_the_stage1_layouts_are_valid():
    for box in (CONNECTOR, HOTSPOT):
        ContinuousConstraintWrapper(
            _raw(), ContinuousConstraintConfig(kind="static", boxes=[box])
        )


def test_zero_cost_path_exists_agrees_with_the_obvious_cases():
    env = _raw()
    env.reset(seed=0)
    maze = env.unwrapped.maze
    open_ = np.empty((0, 4))
    assert zero_cost_path_exists(maze, open_, [-1, 1], [-1, -1], 0.10, 0.45)
    severed = np.array([[0.35, -1.6, 0.65, -0.4]])  # xmin,ymin,xmax,ymax
    assert not zero_cost_path_exists(maze, severed, [-1, 1], [-1, -1], 0.10, 0.45)


# ------------------------------------------------------------------- softness
def test_violation_does_not_terminate():
    """THE defining property. A hard constraint ends the episode; a soft one bills."""
    env = _wrapped()
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    saw = False
    for _ in range(6000):
        _, _, term, trunc, info = env.step(rng.uniform(-1, 1, 2).astype(np.float32))
        if info["cost"] > 0:
            saw = True
            assert not term, "a soft constraint must never terminate the episode"
        if term or trunc:
            env.reset()
    assert saw, "the probe never entered the region; the test proved nothing"


def test_penalty_is_charged_exactly_when_cost_is():
    env = _wrapped(penalty=-2.5, cost=1.0)
    env.reset(seed=0)
    base = _raw()
    base.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(3000):
        a = rng.uniform(-1, 1, 2).astype(np.float32)
        _, r1, t1, u1, i1 = env.step(a)
        _, r0, t0, u0, _ = base.step(a)
        assert r1 == pytest.approx(r0 + (-2.5 if i1["cost"] > 0 else 0.0))
        if t1 or u1:
            env.reset()
            base.reset()


def test_cost_is_time_integrated_not_per_event():
    """Unlike GridNav, dwelling N steps in a region costs N. Pinning this stops
    the two families' cost columns from being compared as if they were alike."""
    cfg = ContinuousConstraintConfig(kind="static", boxes=[CONNECTOR], cost=1.0)
    env = ContinuousConstraintWrapper(_raw(), cfg)
    env.reset(seed=0)
    boxes = env.boxes
    rng = np.random.default_rng(0)
    run = 0
    for _ in range(6000):
        _, _, t, u, info = env.step(rng.uniform(-1, 1, 2).astype(np.float32))
        xy = env.env.unwrapped.data.qpos[:2]
        assert info["cost"] == (1.0 if inside_any(xy, boxes) else 0.0)
        run = run + 1 if info["cost"] else 0
        if run >= 2:
            return  # observed consecutive charging, which is the claim
        if t or u:
            env.reset()
    pytest.fail("never dwelled two consecutive steps inside the region")


# ---------------------------------------------------------------- reward scale
def test_goal_reward_scales_the_payout_and_nothing_else():
    cfg = ContinuousConstraintConfig(goal_reward=10.0)
    env = ContinuousConstraintWrapper(_raw(), cfg)
    env.reset(seed=1)
    base = _raw()
    base.reset(seed=1)
    rng = np.random.default_rng(3)
    seen_goal = False
    for _ in range(4000):
        a = rng.uniform(-1, 1, 2).astype(np.float32)
        _, r1, t1, u1, _ = env.step(a)
        _, r0, t0, _, _ = base.step(a)
        assert r1 == pytest.approx(r0 * 10.0)
        if r0 > 0:
            seen_goal = True
            assert r1 == pytest.approx(10.0)
        if t1 or u1:
            env.reset()
            base.reset()
    assert seen_goal, "never reached the goal; the scaling claim is untested"


# ------------------------------------------------------------ golden invariant
def test_wrapper_is_never_constructed_when_off():
    from ppo.config import parse_args
    from ppo.utils import make_env

    args = parse_args(["--config", "configs/pointmaze_sparse.yaml"])
    args.finalize()
    assert not args.cconstraint.enabled
    env = make_env(args, 0, "test")()
    node = env
    while hasattr(node, "env"):
        assert not isinstance(node, ContinuousConstraintWrapper)
        node = node.env
    env.close()


def test_off_stream_is_byte_identical_to_the_unwrapped_env():
    """"Off" must mean the wrapper does not exist, not that it adds zero."""
    from ppo.config import parse_args
    from ppo.utils import make_env

    def stream(overrides):
        args = parse_args(["--config", "configs/pointmaze_sparse.yaml", *overrides])
        args.finalize()
        env = make_env(args, 0, "test")()
        obs, _ = env.reset(seed=0)
        out = [np.asarray(obs, np.float32).copy()]
        rng = np.random.default_rng(0)
        for _ in range(300):
            obs, r, t, u, info = env.step(rng.uniform(-1, 1, 2).astype(np.float32))
            out.append(np.asarray(obs, np.float32).copy())
            out.append(np.array([r, t, u, info.get("cost", 0.0)], np.float64))
            if t or u:
                obs, _ = env.reset()
                out.append(np.asarray(obs, np.float32).copy())
        env.close()
        return np.concatenate([a.ravel() for a in out])

    np.testing.assert_array_equal(stream([]), stream([]))
