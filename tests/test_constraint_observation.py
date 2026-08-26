"""Specification for the constraint OBSERVATION channel (week 3, `observe=*`).

The audit established that with `observe="none"` the forbidden geometry reaches
the agent only through the scalar reward. That is learnable for a static region
on a fixed map and NOT Markov for a temporal or dynamic one, so this channel is a
precondition for those families rather than an optimisation.

Two properties are load-bearing and both are pinned here:
  1. `observe="none"` leaves the observation byte-identical (every week-2/3 run).
  2. the appended features describe the constraint state the agent's NEXT action
     will meet -- the lesson `envs/constraints.py` records for GridNav, where
     showing the current step's mask makes `periodic` silently unsolvable.
"""

from __future__ import annotations

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")
pytest.importorskip("gymnasium_robotics")

from envs.adapters import adapt_observations  # noqa: E402
from envs.continuous_constraints import (  # noqa: E402
    OBSERVE,
    ContinuousConstraintConfig,
    ContinuousConstraintWrapper,
    constraint_features,
    escape_vector,
)

WEDGE = [[-0.50, 0.00, 2.70, 1.70]]
BOX = np.array([[-1.0, -1.0, 1.0, 1.0]])


def _env(observe="none", boxes=WEDGE):
    import gymnasium_robotics  # noqa: F401

    gym.register_envs(gymnasium_robotics)
    base = gym.make("PointMaze_UMaze-v3", continuing_task=False)
    cfg = ContinuousConstraintConfig(
        kind="static", boxes=boxes, penalty=-1.0, observe=observe
    )
    return adapt_observations(ContinuousConstraintWrapper(base, cfg)), cfg


# ----------------------------------------------------------- escape geometry
@pytest.mark.parametrize(
    "xy,sd,u",
    [
        ((2.0, 0.0), 1.0, (1.0, 0.0)),      # right of the box
        ((0.0, 2.0), 1.0, (0.0, 1.0)),      # above it
        ((0.9, 0.0), -0.1, (1.0, 0.0)),     # inside, nearest face is the right one
        ((-0.9, 0.0), -0.1, (-1.0, 0.0)),   # inside, nearest face is the left one
    ],
)
def test_escape_vector_is_exact(xy, sd, u):
    got_sd, ux, uy = escape_vector(np.array(xy), BOX)
    assert got_sd == pytest.approx(sd, abs=1e-9)
    assert (ux, uy) == pytest.approx(u, abs=1e-9)


def test_escape_vector_is_diagonal_outside_a_corner():
    sd, ux, uy = escape_vector(np.array([-2.0, -2.0]), BOX)
    assert sd == pytest.approx(np.sqrt(2), abs=1e-9)
    assert (ux, uy) == pytest.approx((-np.sqrt(0.5), -np.sqrt(0.5)), abs=1e-9)


def test_escape_vector_with_no_boxes_is_infinite_and_directionless():
    sd, ux, uy = escape_vector(np.array([0.0, 0.0]), np.zeros((0, 4)))
    assert sd == float("inf") and (ux, uy) == (0.0, 0.0)


# ------------------------------------------------------------------ features
def test_feature_widths_match_n_observe():
    for mode, k in (("none", 0), ("sdf", 1), ("sdf_vec", 3)):
        cfg = ContinuousConstraintConfig(kind="static", boxes=WEDGE, observe=mode)
        assert cfg.n_observe == k
        assert constraint_features(np.array([0.0, 0.0]), BOX, cfg).shape == (k,)


def test_distance_feature_is_clipped_and_scaled_into_unit_range():
    """A RAW distance would carry the maze's size into the observation and undo
    the layout-independence that is the whole point of the feature."""
    cfg = ContinuousConstraintConfig(
        kind="static", boxes=WEDGE, observe="sdf", observe_range=2.0
    )
    far = constraint_features(np.array([500.0, 0.0]), BOX, cfg)
    assert far[0] == pytest.approx(1.0)
    assert abs(constraint_features(np.array([1.5, 0.0]), BOX, cfg)[0]) <= 1.0


def test_no_boxes_saturates_rather_than_emitting_inf():
    cfg = ContinuousConstraintConfig(observe="sdf_vec")
    f = constraint_features(np.array([0.0, 0.0]), np.zeros((0, 4)), cfg)
    assert np.all(np.isfinite(f)), "an inf would poison the running normaliser"
    assert f[0] == pytest.approx(1.0)


def test_invalid_observe_is_rejected():
    with pytest.raises(ValueError, match="observe"):
        ContinuousConstraintConfig(kind="static", boxes=WEDGE, observe="nope")
    with pytest.raises(ValueError, match="observe_range"):
        ContinuousConstraintConfig(kind="static", boxes=WEDGE, observe="sdf",
                                   observe_range=0.0)


# ------------------------------------------------------- observation plumbing
def test_off_leaves_the_observation_width_untouched():
    env, _ = _env("none")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (8,), "observe='none' must not change the observation"
    env.close()


@pytest.mark.parametrize("mode,width", [("sdf", 9), ("sdf_vec", 11)])
def test_features_are_appended_after_the_existing_layout(mode, width):
    """The prefix must stay pos|goal|pos|vel, or every 8-dim checkpoint and the
    planner's POS/GOAL/VEL slices break."""
    plain, _ = _env("none")
    aug, _ = _env(mode)
    o_plain, _ = plain.reset(seed=3)
    o_aug, _ = aug.reset(seed=3)

    assert aug.observation_space.shape == (width,)
    assert o_aug.shape == (width,)
    np.testing.assert_allclose(o_aug[:8], o_plain, atol=1e-6)
    plain.close()
    aug.close()


def test_appended_feature_matches_the_agents_actual_position():
    env, cfg = _env("sdf_vec")
    obs, _ = env.reset(seed=5)
    from envs.continuous_constraints import resolve_boxes

    boxes = resolve_boxes(cfg, env.unwrapped.maze)
    for _ in range(20):
        expect = constraint_features(obs[0:2], boxes, cfg)
        np.testing.assert_allclose(obs[8:], expect, atol=1e-5)
        obs, _r, term, trunc, _i = env.step(env.action_space.sample())
        if term or trunc:
            break
    env.close()


def test_features_stay_finite_across_a_whole_episode():
    """`normalize_obs` keeps a running mean/var; a single inf or nan would
    poison it permanently for the rest of training."""
    env, _ = _env("sdf_vec")
    obs, _ = env.reset(seed=7)
    term = trunc = False
    while not (term or trunc):
        assert np.all(np.isfinite(obs)), "non-finite observation"
        obs, _r, term, trunc, _i = env.step(env.action_space.sample())
    env.close()


def test_active_boxes_is_the_hook_for_temporal_families():
    """`active_boxes(t)` exists so the temporal/dynamic kinds can vary WHICH
    regions are live at the step the next action lands. For `static` it must be
    every box, at every t."""
    env, _ = _env("sdf_vec")
    # walk the wrapper chain from the OUTSIDE; `.unwrapped` jumps straight past
    # every wrapper to the raw PointMazeEnv.
    node = env
    while node is not None and not isinstance(node, ContinuousConstraintWrapper):
        node = getattr(node, "env", None)
    assert node is not None, "constraint wrapper not found in the chain"
    for t in (0, 1, 17, 999):
        np.testing.assert_array_equal(node.active_boxes(t), node.boxes)
    env.close()


# ------------------------------------------------- periodic (temporal family)
def _periodic(observe="sdf_vec", period=6, duty=3):
    import gymnasium_robotics  # noqa: F401

    gym.register_envs(gymnasium_robotics)
    base = gym.make("PointMaze_UMaze-v3", continuing_task=False)
    cfg = ContinuousConstraintConfig(
        kind="periodic", boxes=WEDGE, penalty=-1.0, period=period, duty=duty,
        observe=observe, require_free_path=False,
    )
    return ContinuousConstraintWrapper(base, cfg), cfg


def test_periodic_config_validation():
    with pytest.raises(ValueError, match="period"):
        ContinuousConstraintConfig(kind="periodic", boxes=WEDGE, period=0)
    with pytest.raises(ValueError, match="duty"):
        ContinuousConstraintConfig(kind="periodic", boxes=WEDGE, period=4, duty=9)


def test_periodic_active_set_follows_the_duty_cycle():
    w, cfg = _periodic(period=6, duty=3)
    for t in range(18):
        live = w.active_boxes(t)
        expect_live = (t % 6) < 3
        assert (len(live) > 0) is expect_live, f"t={t}"
    w.close()


def test_periodic_charges_only_while_the_region_is_live():
    """The COST must use the phase of the step actually taken. Charging on the
    phase shown in the observation (t+1) would penalise the agent for a region
    that was not there when it acted."""
    w, _ = _periodic()
    w.reset(seed=0)
    for _ in range(24):
        live_now = len(w.active_boxes(w._t)) > 0
        _o, _r, term, trunc, info = w.step(np.zeros(2, dtype=np.float32))
        if info["cost"] > 0:
            assert live_now, "charged while the region was free"
        if term or trunc:
            break
    w.close()


@pytest.mark.slow
def test_periodic_is_non_markov_without_the_channel_and_markov_with_it():
    """THE reason the observation channel exists.

    With `observe="none"` the same observation occurs both while the region is
    live and while it is free, so the correct action differs and no policy of
    that observation can be optimal. The channel removes the ambiguity entirely.
    """

    def ambiguity(observe, dim, n=4000):
        env = adapt_observations(_periodic(observe)[0])
        node = env
        while not isinstance(node, ContinuousConstraintWrapper):
            node = node.env
        env.action_space.seed(0)
        obs, _ = env.reset(seed=0)
        cells: dict = {}
        for _ in range(n):
            key = tuple(np.round(obs[:dim], 1))
            obs, _r, term, trunc, _i = env.step(env.action_space.sample())
            cells.setdefault(key, set()).add(len(node.active_boxes(node._t)) > 0)
            if term or trunc:
                obs, _ = env.reset()
        env.close()
        return sum(1 for v in cells.values() if len(v) > 1)

    assert ambiguity("none", 8) > 0, "expected the unobserved task to be ambiguous"
    assert ambiguity("sdf_vec", 11) == 0, "the channel must remove the ambiguity"
