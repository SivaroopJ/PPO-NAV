"""Stage 1b -- `cconstraint.shape`: HOW the penalty is charged.

Stage 1's wedge run avoided its forbidden region almost perfectly (0.4% of steps
inside, against 30.5% unconstrained) and still failed: success 0.249 against
random's 0.231, return negative. The rollouts showed why and the measurement
confirmed it -- the agent swapped one wall for the other:

    median distance to nearest wall   0.315 -> 0.103
    steps within 0.15 of a wall       16.9% -> 90.9%

A `binary` penalty is piecewise constant, so the gradient of expected penalty
w.r.t. position is zero everywhere except a delta at the boundary. The agent
learns THAT the region is bad but never HOW CLOSE it is, every positive margin
looks alike, and the variance-minimising choice is the largest one available.

These tests pin the alternatives that give the gradient back.
"""

from __future__ import annotations

import numpy as np
import pytest

from envs.continuous_constraints import (
    SHAPES,
    ContinuousConstraintConfig,
    penalty_at,
    signed_distance,
)

BOXES = np.array([[-1.85, -0.85, 0.85, 0.85]])  # the Stage 1 wedge moat
P = -1.0


def cfg(shape, **kw):
    return ContinuousConstraintConfig(
        kind="static",
        boxes=[[-0.5, 0.0, 2.7, 1.7]],
        penalty=P,
        shape=shape,
        **kw,
    )


# ------------------------------------------------------------ signed distance
def test_signed_distance_sign_convention():
    assert signed_distance([2.0, 0.0], BOXES) > 0      # outside
    assert signed_distance([0.0, 0.0], BOXES) < 0      # inside
    assert signed_distance([0.85, 0.0], BOXES) == pytest.approx(0.0, abs=1e-9)


def test_signed_distance_depth_is_to_the_nearest_face():
    # centre of a 2.7 x 1.7 box: nearest face is the long one, half of 1.7
    assert signed_distance([-0.5, 0.0], BOXES) == pytest.approx(-0.85)


def test_signed_distance_with_no_boxes_is_infinite():
    assert signed_distance([0.0, 0.0], np.empty((0, 4))) == float("inf")


# -------------------------------------------------------------------- shapes
@pytest.mark.parametrize("shape", SHAPES)
def test_penalty_is_never_positive(shape):
    for x in np.linspace(-3, 3, 61):
        for y in np.linspace(-2, 2, 41):
            assert penalty_at([x, y], BOXES, cfg(shape)) <= 0.0


@pytest.mark.parametrize("shape", ["binary", "linear_depth", "margin_ramp", "inverse_dist"])
def test_every_shape_reaches_full_penalty_deep_inside(shape):
    """Whatever the ramp does near the edge, being well inside costs `penalty`."""
    assert penalty_at([-0.5, 0.0], BOXES, cfg(shape)) == pytest.approx(P)


@pytest.mark.parametrize("shape", ["linear_depth", "margin_ramp", "inverse_dist"])
def test_continuous_across_the_boundary(shape):
    """The whole point of Stage 1b. `binary` jumps the full penalty at d=0; these
    must not, or they reintroduce the cliff that caused the wall-hugging."""
    inner = penalty_at([0.85 - 1e-4, 0.0], BOXES, cfg(shape))
    outer = penalty_at([0.85 + 1e-4, 0.0], BOXES, cfg(shape))
    assert abs(outer - inner) < 0.02 * abs(P)


def test_binary_really_does_jump_at_the_boundary():
    """The control. If this ever became continuous the comparison would be void."""
    inner = penalty_at([0.85 - 1e-4, 0.0], BOXES, cfg("binary"))
    outer = penalty_at([0.85 + 1e-4, 0.0], BOXES, cfg("binary"))
    assert abs(outer - inner) == pytest.approx(abs(P))


def test_linear_depth_scales_with_penetration():
    shallow = penalty_at([0.80, 0.0], BOXES, cfg("linear_depth"))
    deeper = penalty_at([0.40, 0.0], BOXES, cfg("linear_depth"))
    assert 0.0 > shallow > deeper >= P


def test_linear_depth_and_binary_agree_outside():
    """They share an optimum -- both vanish outside the region -- which is what
    makes them a clean learnability comparison rather than two different MDPs."""
    for x in (0.9, 1.2, 1.8, 2.5):
        assert penalty_at([x, 0.0], BOXES, cfg("linear_depth")) == 0.0
        assert penalty_at([x, 0.0], BOXES, cfg("binary")) == 0.0


def test_margin_ramp_is_zero_beyond_the_margin_and_negative_inside_it():
    c = cfg("margin_ramp", margin=0.25)
    assert penalty_at([0.85 + 0.30, 0.0], BOXES, c) == 0.0
    mid = penalty_at([0.85 + 0.125, 0.0], BOXES, c)
    assert mid == pytest.approx(P * 0.5, abs=1e-6)


def test_margin_ramp_decreases_monotonically_towards_the_region():
    c = cfg("margin_ramp", margin=0.25)
    vals = [penalty_at([0.85 + d, 0.0], BOXES, c) for d in (0.24, 0.18, 0.12, 0.06, 0.01)]
    assert all(b <= a for a, b in zip(vals, vals[1:]))


def test_inverse_dist_decays_but_never_reaches_zero():
    c = cfg("inverse_dist", sigma=0.20)
    vals = [penalty_at([0.85 + d, 0.0], BOXES, c) for d in (0.05, 0.2, 0.5, 1.0)]
    assert all(b > a for a, b in zip(vals, vals[1:]))  # rising toward 0
    assert all(v < 0.0 for v in vals)


def test_cost_only_contributes_nothing_to_the_reward():
    for x in (-0.5, 0.0, 0.85, 1.5):
        assert penalty_at([x, 0.0], BOXES, cfg("cost_only")) == 0.0


# ------------------------------------------------------------------ config
@pytest.mark.parametrize(
    "kw",
    [
        dict(shape="bogus"),
        dict(shape="margin_ramp", margin=0.0),
        dict(shape="margin_ramp", margin=-1.0),
        dict(shape="inverse_dist", sigma=0.0),
    ],
)
def test_bad_shape_config_raises(kw):
    with pytest.raises(ValueError):
        ContinuousConstraintConfig(kind="static", boxes=[[0, 0, 1, 1]], **kw)


def test_shape_defaults_to_binary():
    assert ContinuousConstraintConfig().shape == "binary"


# ----------------------------------------------------- the wrapper end-to-end
gym = pytest.importorskip("gymnasium")
pytest.importorskip("gymnasium_robotics")

from envs.continuous_constraints import ContinuousConstraintWrapper  # noqa: E402

WEDGE = [-0.50, 0.00, 2.70, 1.70]


def _env(shape, **kw):
    import gymnasium_robotics  # noqa: F401

    c = ContinuousConstraintConfig(kind="static", boxes=[WEDGE], shape=shape, **kw)
    return ContinuousConstraintWrapper(
        gym.make("PointMaze_UMaze-v3", continuing_task=False), c
    )


@pytest.mark.parametrize("shape", SHAPES)
def test_cost_stays_the_binary_indicator_for_every_shape(shape):
    """THE comparability invariant.

    `cost` is what is measured; the shape is only the training device. If a shape
    changed cost too, "shape X reached lower cost" would be meaningless because
    each arm would be graded on its own yardstick.
    """
    env = _env(shape)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    saw_in = saw_out = False
    for _ in range(4000):
        _, _, t, u, info = env.step(rng.uniform(-1, 1, 2).astype(np.float32))
        xy = env.env.unwrapped.data.qpos[:2]
        expected = 1.0 if signed_distance(xy, env.boxes) <= 0.0 else 0.0
        assert info["cost"] == expected
        saw_in |= expected == 1.0
        saw_out |= expected == 0.0
        if t or u:
            env.reset()
    assert saw_in and saw_out, "probe never covered both sides; test proved nothing"


def test_cost_only_leaves_the_reward_untouched():
    """The Lagrangian baseline: cost is logged, reward is the bare task reward."""
    env = _env("cost_only")
    env.reset(seed=0)
    import gymnasium_robotics  # noqa: F401

    base = gym.make("PointMaze_UMaze-v3", continuing_task=False)
    base.reset(seed=0)
    rng = np.random.default_rng(0)
    charged = False
    for _ in range(3000):
        a = rng.uniform(-1, 1, 2).astype(np.float32)
        _, r1, t1, u1, i1 = env.step(a)
        _, r0, _, _, _ = base.step(a)
        assert r1 == pytest.approx(r0)
        charged |= i1["cost"] > 0
        if t1 or u1:
            env.reset()
            base.reset()
    assert charged, "cost was never charged, so the claim is untested"


def test_margin_ramp_charges_reward_while_cost_is_still_zero():
    """The defining behaviour of a warning band: pay before you are illegal."""
    env = _env("margin_ramp", margin=0.25, penalty=-1.0)
    env.reset(seed=0)
    rng = np.random.default_rng(1)
    found = False
    for _ in range(6000):
        _, r, t, u, info = env.step(rng.uniform(-1, 1, 2).astype(np.float32))
        xy = env.env.unwrapped.data.qpos[:2]
        d = signed_distance(xy, env.boxes)
        if 0.0 < d < 0.25:
            assert info["cost"] == 0.0, "inside the band is still legal"
            found = True
        if t or u:
            env.reset()
    assert found, "never entered the warning band"
