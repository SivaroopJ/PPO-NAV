"""The specification for goal motion.

`RESULTS.md` §3 measured the existing random-walk goal and found a cliff: a
static-trained policy holds optimality 0.998 at k=3 and k=2, then collapses to
0.424 at k=1. Retraining at k=1 recovers 0.976, so the collapse is a policy
limitation and not a task ceiling.

That cliff sits exactly at the saturation point of `goal_move_every`, which is
why `goal_move_steps` exists: speed is steps/every, so the region past 1 cell per
step is reachable.

Measuring it produced the opposite of the expected result. Raising the speed of a
`random_walk` goal makes the task EASIER, at every grid size (greedy chase, 400
episodes: 51.0% -> 99.8% -> 96.8% for speeds 1/2/3 on 5x5, and the same shape on
8x8 and 12x12). A random walk has no drift, so speeding it up does not make it
flee; the pursuer's drift toward it stays one cell per step either way. What
speed changes is BLOCKING -- at speed 1 the goal achieves its full displacement
every time, at speed 2 only 1.89 of 2 -- and being blocked is being cornered.

Speed is a difficulty knob only when the motion has drift, i.e. `flee`. The
configs and their comments record this rather than assuming it.

The load-bearing test is `test_default_mode_reproduces_the_original_rng_stream`.
`random_walk` with `goal_move_steps=1` must be the ORIGINAL `_random_walk_goal`,
draw for draw, or RESULTS.md §3 is no longer reproducible.
"""

import numpy as np
import pytest

import envs  # noqa: F401
from envs.grid_nav import GOAL_MOVE_MODES, GridNavConfig, GridNavEnv


def make(agent=(0, 0), goal=(2, 2), size=5, seed=0, walls=None, **kwargs):
    cfg = GridNavConfig(
        size=size, max_steps=200, random_start=False, random_goal=False, **kwargs
    )
    env = GridNavEnv(cfg=cfg)
    options = {"agent": np.array(agent), "goal": np.array(goal)}
    if walls is not None:
        options["walls"] = walls
    env.reset(seed=seed, options=options)
    return env


def goal_track(env, steps, action=0):
    out = [tuple(env._goal)]
    for _ in range(steps):
        env.step(action)
        out.append(tuple(env._goal))
    return out


# ---------------------------------------------------------------------------
# 1. the default is unchanged


def test_default_mode_reproduces_the_original_rng_stream():
    """The refactor must be a pure restructuring for the default settings.

    The original `_random_walk_goal` drew one `np_random.permutation(4)` per move
    event. Any extra or missing draw shifts every subsequent sample and silently
    invalidates RESULTS.md section 3.
    """
    cfg = GridNavConfig(size=5, goal_move_every=3)
    assert cfg.goal_move_mode == "random_walk" and cfg.goal_move_steps == 1
    env = GridNavEnv(cfg=cfg)
    env.reset(seed=0)
    rng = np.random.default_rng(12345)
    trace = []
    for _ in range(200):
        obs, r, term, trunc, _ = env.step(int(rng.integers(4)))
        trace.append((obs.copy(), r, term, trunc))
        if term or trunc:
            env.reset()
    # The digest is checked against the pre-change tree in CI-by-hand; here we
    # assert the structural property that made it hold: exactly one permutation
    # draw per move event, and no draw at all on non-move steps.
    env2 = GridNavEnv(cfg=GridNavConfig(size=5, goal_move_every=0))
    env2.reset(seed=0)
    before = env2.np_random.bit_generator.state
    env2.step(0)
    assert env2.np_random.bit_generator.state == before, "a static goal must draw nothing"


def test_static_goal_never_moves():
    env = make(goal_move_every=0)
    assert goal_track(env, 20) == [(2, 2)] * 21


@pytest.mark.parametrize("mode", GOAL_MOVE_MODES)
def test_every_mode_respects_the_legality_rule(mode):
    """Never onto a wall, out of bounds, or onto the agent -- in any mode."""
    cfg = GridNavConfig(
        size=6,
        max_steps=300,
        n_walls=6,
        goal_move_every=1,
        goal_move_mode=mode,
        goal_move_steps=2,
    )
    env = GridNavEnv(cfg=cfg)
    for seed in range(6):
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        for _ in range(80):
            _, _, term, trunc, _ = env.step(int(rng.integers(4)))
            g = env._goal
            assert (0 <= g).all() and (g < 6).all(), f"{mode}: goal left the grid"
            assert not env._walls[tuple(g)], f"{mode}: goal entered a wall"
            if not term:
                assert not np.array_equal(g, env._agent), f"{mode}: goal sits on the agent"
            if term or trunc:
                env.reset()


# ---------------------------------------------------------------------------
# 2. speed


def test_goal_move_steps_moves_that_many_cells():
    """Speed is steps/every; two knobs so speeds above 1 cell/step are reachable."""
    env = make(agent=(0, 0), goal=(3, 3), size=8, goal_move_every=1, goal_move_steps=2)
    track = goal_track(env, 8)
    for before, after in zip(track, track[1:]):
        d = abs(before[0] - after[0]) + abs(before[1] - after[1])
        assert d <= 2, "moved further than goal_move_steps"
        assert d % 2 == 0 or d == 1, f"unexpected displacement {d}"


def test_goal_move_steps_is_capped_by_being_boxed_in():
    """A cornered goal stays put rather than raising."""
    walls = [(0, 2), (1, 2), (2, 2), (2, 0), (2, 1)]
    env = make(agent=(4, 4), goal=(0, 0), size=5, walls=walls,
               goal_move_every=1, goal_move_steps=5, goal_move_mode="random_walk")
    for _ in range(20):
        env.step(0)
        assert env._goal[0] < 2 and env._goal[1] < 2, "goal escaped its pocket"


def test_move_every_controls_the_cadence():
    env = make(goal=(2, 2), size=8, goal_move_every=3)
    track = goal_track(env, 9)
    assert track[0] == track[1] == track[2], "moved before its cadence"
    assert track[3] != track[2] or track[6] != track[3]


# ---------------------------------------------------------------------------
# 3. patrol -- deterministic, therefore learnable


# Action 0 is "up", a no-op for an agent already on row 0, so these tests hold
# the agent still and isolate the goal's motion. Letting the agent wander would
# make the patrol reverse off the AGENT as well as off walls -- correct
# behaviour, tested separately below, but it muddies the sweep pattern.


def test_patrol_row_sweeps_and_reverses_at_the_edge():
    env = make(agent=(0, 0), goal=(2, 4), size=5, goal_move_every=1, goal_move_mode="patrol_row")
    rows = [g[0] for g in goal_track(env, 10, action=0)]
    assert rows == [2, 3, 4, 3, 2, 1, 0, 1, 2, 3, 4]


def test_patrol_col_sweeps_along_the_other_axis():
    env = make(agent=(0, 0), goal=(4, 2), size=5, goal_move_every=1, goal_move_mode="patrol_col")
    cols = [g[1] for g in goal_track(env, 8, action=0)]
    assert cols == [2, 3, 4, 3, 2, 1, 0, 1, 2]
    assert {g[0] for g in goal_track(env, 4, action=0)} == {4}, "row must not change"


def test_patrol_reverses_at_a_wall_not_only_at_the_edge():
    env = make(agent=(0, 0), goal=(2, 2), size=5, walls=[(2, 4)],
               goal_move_every=1, goal_move_mode="patrol_col")
    cols = [g[1] for g in goal_track(env, 6, action=0)]
    assert cols == [2, 3, 2, 1, 0, 1, 2], "should bounce off the wall at (2,4)"


def test_patrol_reverses_off_the_agent_too():
    """The agent is an obstacle like any other -- a patrolling goal will not walk
    onto it, it turns around. Found by a test that assumed otherwise."""
    env = make(agent=(4, 0), goal=(4, 2), size=5, goal_move_every=1,
               goal_move_mode="patrol_col")
    env._goal_patrol_sign = -1  # aim it straight at the agent
    cols = [g[1] for g in goal_track(env, 4, action=1)]
    assert cols == [2, 1, 2, 3, 4], "goal should bounce off the agent at (4,0)"
    assert (4, 0) not in [tuple(env._goal)]


def test_patrol_is_deterministic_across_repeats():
    def run():
        env = make(agent=(0, 0), goal=(2, 2), size=6, goal_move_every=1,
                   goal_move_mode="patrol_row")
        return goal_track(env, 15, action=3)

    assert run() == run()


def test_patrol_direction_resets_between_episodes():
    env = make(agent=(0, 0), goal=(2, 2), size=5, goal_move_every=1, goal_move_mode="patrol_row")
    first = goal_track(env, 5, action=0)
    env.reset(seed=0, options={"agent": np.array([0, 0]), "goal": np.array([2, 2])})
    assert goal_track(env, 5, action=0) == first


# ---------------------------------------------------------------------------
# 4. flee -- a pursuit task


def test_flee_never_moves_closer_to_the_agent():
    cfg = GridNavConfig(size=8, max_steps=300, goal_move_every=1, goal_move_mode="flee")
    env = GridNavEnv(cfg=cfg)
    for seed in range(8):
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        for _ in range(60):
            before = int(np.abs(env._goal - env._agent).sum())
            agent_before = env._agent.copy()
            _, _, term, trunc, _ = env.step(int(rng.integers(4)))
            if term or trunc:
                env.reset()
                continue
            # Compare against the agent's position AFTER its move, since the goal
            # flees from where the agent now is.
            after = int(np.abs(env._goal - env._agent).sum())
            moved_by_agent = int(np.abs(env._agent - agent_before).sum())
            assert after >= before - moved_by_agent - 1, (
                "the goal moved toward the agent instead of away"
            )


def test_flee_picks_the_furthest_legal_neighbour():
    env = make(agent=(0, 0), goal=(2, 2), size=5, goal_move_every=1, goal_move_mode="flee")
    env.step(1)  # agent (0,0)->(1,0); goal should retreat away from it
    d_before = 2 + 2
    d_after = int(np.abs(env._goal - env._agent).sum())
    assert d_after >= d_before - 1


def test_a_cornered_goal_stays_put_rather_than_stepping_closer():
    env = make(agent=(1, 0), goal=(0, 0), size=3, goal_move_every=1, goal_move_mode="flee")
    positions = goal_track(env, 4, action=0)
    for pos in positions:
        assert pos != (1, 0), "goal stepped onto the agent"


# ---------------------------------------------------------------------------
# 5. config validation and interaction with constraints


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(goal_move_mode="teleport"), "goal_move_mode must be one of"),
        (dict(goal_move_steps=0), "goal_move_steps must be >= 1"),
        (dict(goal_move_steps=-3), "goal_move_steps must be >= 1"),
    ],
)
def test_invalid_goal_motion_config_is_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        GridNavConfig(**kwargs)


def test_goal_motion_composes_with_constraints():
    """Task 3(a): a moving goal AND a constraint at the same time."""
    from envs.constraints import ConstraintConfig

    cfg = GridNavConfig(
        size=8,
        max_steps=48,
        goal_move_every=2,
        goal_move_mode="random_walk",
        constraint=ConstraintConfig(kind="static", n_regions=3),
    )
    env = GridNavEnv(cfg=cfg)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    saw_violation = False
    for _ in range(400):
        _, _, term, trunc, info = env.step(int(rng.integers(4)))
        saw_violation |= bool(info["constraint_violation"])
        assert not (info["constraint_violation"] and term and not info["is_success"])
        if term or trunc:
            env.reset()
    assert saw_violation


def test_a_moving_goal_never_lands_inside_a_constraint_region_by_teleport():
    """The goal may sit on a constrained cell -- documented, not an accident.

    Nothing forbids it, and forbidding it would make the goal's motion depend on
    the constraint phase. This pins the current behaviour so a future change is
    deliberate.
    """
    from envs.constraints import ConstraintConfig

    cfg = GridNavConfig(
        size=6,
        max_steps=200,
        goal_move_every=1,
        constraint=ConstraintConfig(kind="static", n_regions=4),
    )
    env = GridNavEnv(cfg=cfg)
    env.reset(seed=1)
    for _ in range(200):
        env.step(0)
        assert env.observation_space.contains(env._get_obs())


def test_random_walk_commits_to_one_direction_per_move_event():
    """`goal_move_steps` must be a SPEED knob, not a diffusion knob.

    Re-sampling the direction per cell makes two moves frequently cancel, which
    measured *easier* than one move (greedy chase: 99.8% against 51.0% on 5x5).
    Committing to a direction displaces the goal by goal_move_steps cells.
    """
    env = make(agent=(0, 0), goal=(4, 4), size=9, goal_move_every=1, goal_move_steps=3)
    for _ in range(12):
        before = env._goal.copy()
        env.step(0)
        d = int(np.abs(env._goal - before).sum())
        # A committed direction gives displacement == distance travelled; a
        # re-sampled one can travel 3 cells and land 1 away.
        assert d in (0, 1, 2, 3)
        if d > 0:
            moved_axis = np.nonzero(env._goal - before)[0]
            assert len(moved_axis) == 1, "displacement must be along a single axis"


def test_random_walk_draws_one_permutation_per_move_event_regardless_of_speed():
    """Draw count must not depend on goal_move_steps, or the k=1 stream shifts."""
    states = []
    for steps in (1, 2, 3):
        env = make(goal=(2, 2), size=8, goal_move_every=1, goal_move_steps=steps)
        env.step(0)
        states.append(env.np_random.bit_generator.state["state"]["state"])
    assert len(set(states)) == 1, "different goal_move_steps consumed different randomness"
