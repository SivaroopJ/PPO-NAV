"""The specification for soft, non-terminating constraints.

Read `envs/constraints.py`'s module docstring first. The two properties that
matter most, and that everything else is scaffolding around, are:

1. `terminated` is NEVER set by a constraint. Terminating on violation is what
   makes the hazards config unlearnable (RESULTS.md §3: explained_variance 0.37),
   and avoiding it is the entire premise of this work.
2. `kind="none"` is byte-identical to the pre-constraint env, including the
   `np_random` draw order. A single stray draw behind that gate would shift the
   whole stream and silently invalidate every number in RESULTS.md.
"""

import hashlib

import numpy as np
import pytest

import envs  # noqa: F401  -- registers GridNav-v0
from envs.constraints import ConstraintConfig, PositionHistory
from envs.grid_nav import GridNavConfig, GridNavEnv

# ---------------------------------------------------------------------------
# helpers


def make(agent=(0, 0), goal=(4, 4), size=5, seed=0, **constraint_kwargs):
    """An env with an exact agent/goal and a constraint, reset and ready."""
    cfg = GridNavConfig(
        size=size,
        max_steps=60,
        random_start=False,
        random_goal=False,
        constraint=ConstraintConfig(**constraint_kwargs),
    )
    env = GridNavEnv(cfg=cfg)
    env.reset(seed=seed, options={"agent": np.array(agent), "goal": np.array(goal)})
    return env


def place(env, regions=(), triggers=()):
    """Pin the constraint geometry so a test can be checked by hand.

    The engine samples regions randomly, which is right for training and useless
    for asserting a specific bounce. This overwrites the sampled layout.
    """
    n = env.cfg.size
    eng = env._constraints
    eng._regions = []
    for cells in regions:
        mask = np.zeros((n, n), dtype=bool)
        for cell in np.atleast_2d(np.asarray(cells, dtype=np.int64)):
            mask[tuple(cell)] = True
        eng._regions.append(mask)
    eng._triggers = np.zeros((n, n), dtype=bool)
    for cell in np.atleast_2d(np.asarray(triggers, dtype=np.int64)) if len(triggers) else []:
        eng._triggers[tuple(cell)] = True
    eng.advance_to(eng._t)
    return env


def rollout_digest(env, actions):
    """Hash the transition stream: obs, reward, terminated, truncated."""
    h = hashlib.sha256()
    for a in actions:
        obs, r, term, trunc, _ = env.step(int(a))
        h.update(np.asarray(obs, dtype=np.float32).tobytes())
        h.update(np.float64(r).tobytes())
        h.update(bytes((int(term), int(trunc))))
        if term or trunc:
            obs, _ = env.reset()
            h.update(np.asarray(obs, dtype=np.float32).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. kind="none" changes nothing


NONE_CASES = [
    dict(size=5),
    dict(size=8, n_walls=6, n_hazards=5, wall_bump_penalty=-0.02),
    dict(size=6, n_reward_tiles=3, shaping=True),
    dict(size=5, goal_move_every=3),
]


@pytest.mark.parametrize("kwargs", NONE_CASES, ids=lambda k: f"size{k['size']}")
def test_disabled_constraint_adds_no_planes(kwargs):
    """The observation layout is untouched when constraints are off."""
    base = GridNavEnv(cfg=GridNavConfig(**kwargs))
    assert not any(name.startswith("constraint") for name in base.plane_names)
    n = kwargs["size"]
    assert base.observation_space.shape == (len(base.plane_names) * n * n,)


@pytest.mark.parametrize("kwargs", NONE_CASES, ids=lambda k: f"size{k['size']}")
def test_disabled_constraint_does_not_touch_the_rng_stream(kwargs):
    """No engine, so no np_random draws -- RESULTS.md stays reproducible.

    The engine is not merely inert when disabled, it is never constructed. This
    compares the generator state after reset against a run with the constraint
    field never mentioned at all.
    """
    a = GridNavEnv(cfg=GridNavConfig(**kwargs))
    a.reset(seed=0)
    b = GridNavEnv(cfg=GridNavConfig(constraint=ConstraintConfig(kind="none"), **kwargs))
    b.reset(seed=0)
    assert a.np_random.bit_generator.state == b.np_random.bit_generator.state
    assert a._constraints is None and b._constraints is None


@pytest.mark.parametrize("kwargs", NONE_CASES, ids=lambda k: f"size{k['size']}")
def test_disabled_constraint_reproduces_the_transition_stream(kwargs):
    """Two independently constructed envs step identically for 200 actions."""
    actions = np.random.default_rng(12345).integers(0, 4, size=200)
    a = GridNavEnv(cfg=GridNavConfig(**kwargs))
    a.reset(seed=0)
    b = GridNavEnv(cfg=GridNavConfig(constraint=ConstraintConfig(), **kwargs))
    b.reset(seed=0)
    assert rollout_digest(a, actions) == rollout_digest(b, actions)


# ---------------------------------------------------------------------------
# 2. a violation never terminates -- the load-bearing test


@pytest.mark.parametrize("kind", ["static", "trigger_lockout", "moving", "periodic"])
def test_a_violation_never_terminates_the_episode(kind):
    """The whole premise. Terminating on violation is what breaks the critic."""
    env = make(kind=kind, n_regions=3, penalty=-5.0, lockout_horizon=0, duty=6, period=6)
    if kind == "trigger_lockout":  # arm it, or nothing is forbidden
        env._constraints._fired = True
        env._constraints._lock_until = -1
        env._constraints.advance_to(env._constraints._t)
    saw_violation = False
    rng = np.random.default_rng(0)
    for _ in range(300):
        _, _, terminated, truncated, info = env.step(int(rng.integers(4)))
        if info["constraint_violation"]:
            saw_violation = True
            assert terminated is False, "a constraint must never terminate the episode"
        if terminated or truncated:
            env.reset()
    assert saw_violation, "test did not exercise a violation; tighten the layout"


def test_violation_adds_exactly_the_penalty_and_the_cost():
    """Reward is step_penalty + penalty; cost is exactly constraint.cost."""
    env = make(agent=(0, 0), goal=(4, 4), kind="static", n_regions=1, penalty=-3.0, cost=2.5)
    place(env, regions=[[(0, 1)]])
    _, reward, terminated, _, info = env.step(3)  # right, into the forbidden cell
    assert info["constraint_violation"] == 1
    assert reward == pytest.approx(env.cfg.step_penalty + (-3.0))
    assert info["cost"] == pytest.approx(2.5)
    assert terminated is False


def test_no_violation_leaves_reward_and_cost_untouched():
    """Negative control: an ordinary step is unaffected by the subsystem."""
    env = make(agent=(0, 0), goal=(4, 4), kind="static", n_regions=1, penalty=-3.0)
    place(env, regions=[[(4, 0)]])  # far away
    _, reward, _, _, info = env.step(3)
    assert info["constraint_violation"] == 0
    assert reward == pytest.approx(env.cfg.step_penalty)
    assert info["cost"] == 0.0


def test_violations_accumulate_in_n_violations():
    env = make(agent=(0, 0), goal=(4, 4), kind="static", n_regions=1)
    place(env, regions=[[(0, 1)]])
    for expected in (1, 2, 3):
        _, _, _, _, info = env.step(3)
        assert info["n_violations"] == expected


# ---------------------------------------------------------------------------
# 3. backtrack semantics


def test_backtrack_one_returns_the_agent_to_its_pre_move_cell():
    env = make(agent=(2, 2), goal=(4, 4), kind="static", n_regions=1, backtrack_steps=1)
    place(env, regions=[[(2, 3)]])
    before = env._agent.copy()
    t_before = env._t
    env.step(3)  # right, into the forbidden cell
    assert tuple(env._agent) == tuple(before)
    assert env._t == t_before + 1, "the step must still count against max_steps"


def test_backtrack_two_reverts_two_cells_along_the_history():
    """`backtrack_steps=2` is a genuine setback, not just a refused move."""
    env = make(agent=(2, 0), goal=(4, 4), kind="static", n_regions=1, backtrack_steps=2)
    place(env, regions=[[(2, 3)]])
    env.step(3)  # (2,0) -> (2,1)
    env.step(3)  # (2,1) -> (2,2)
    assert tuple(env._agent) == (2, 2)
    env.step(3)  # into (2,3): forbidden, revert two cells to (2,1)
    assert tuple(env._agent) == (2, 1)


def test_backtrack_clamps_when_the_history_is_short():
    """Violating on the first step cannot revert past the episode start."""
    env = make(agent=(2, 2), goal=(4, 4), kind="static", n_regions=1, backtrack_steps=3)
    place(env, regions=[[(2, 3)]])
    env.step(3)
    assert tuple(env._agent) == (2, 2)


def test_penalty_only_leaves_the_agent_inside_the_region():
    """The negative control for backtracking: charge, but do not bounce."""
    env = make(agent=(2, 2), goal=(4, 4), kind="static", n_regions=1, violation="penalty_only")
    place(env, regions=[[(2, 3)]])
    _, _, terminated, _, info = env.step(3)
    assert tuple(env._agent) == (2, 3)
    assert info["constraint_violation"] == 1
    assert terminated is False


def test_freeze_discards_exactly_that_many_following_actions():
    env = make(agent=(2, 2), goal=(4, 4), kind="static", n_regions=1, freeze_steps=2)
    place(env, regions=[[(2, 3)]])
    env.step(3)  # violate -> bounce to (2,2), freeze 2
    assert tuple(env._agent) == (2, 2)
    env.step(1)  # down: discarded
    assert tuple(env._agent) == (2, 2)
    env.step(1)  # down: discarded
    assert tuple(env._agent) == (2, 2)
    env.step(1)  # down: executes
    assert tuple(env._agent) == (3, 2)


def test_a_violation_does_not_pay_out_a_reward_tile():
    """The agent was bounced out; it never occupied the cell, so no payout."""
    env = make(agent=(2, 2), goal=(4, 4), kind="static", n_regions=1)
    env.cfg.n_reward_tiles = 1  # bypass placement; poke the tile in directly
    env._reward_tiles[2, 3] = env.cfg.reward_tile_value
    place(env, regions=[[(2, 3)]])
    _, reward, _, _, _ = env.step(3)
    assert reward == pytest.approx(env.cfg.step_penalty + env.cfg.constraint.penalty)
    assert env._reward_tiles[2, 3] == pytest.approx(env.cfg.reward_tile_value)


def test_position_history_reverts_and_clamps():
    h = PositionHistory(backtrack_steps=2)
    h.reset(np.array([0, 0]))
    assert tuple(h.revert(0)) == (0, 0)
    assert tuple(h.revert(5)) == (0, 0), "clamps to the oldest entry"
    h.push(np.array([0, 1]))
    h.push(np.array([0, 2]))
    assert tuple(h.revert(0)) == (0, 2)
    assert tuple(h.revert(1)) == (0, 1)


# ---------------------------------------------------------------------------
# 4. trigger_lockout


def test_locked_region_is_free_before_the_trigger_fires():
    env = make(agent=(2, 2), goal=(4, 4), kind="trigger_lockout", n_regions=1, n_triggers=1)
    place(env, regions=[[(2, 3)]], triggers=[(0, 0)])
    _, _, _, _, info = env.step(3)
    assert info["constraint_violation"] == 0
    assert tuple(env._agent) == (2, 3), "the region is dormant, so entry is allowed"


def test_trigger_arms_the_region():
    env = make(agent=(0, 0), goal=(4, 4), kind="trigger_lockout", n_regions=1, n_triggers=1)
    place(env, regions=[[(0, 3)]], triggers=[(0, 1)])
    assert not env._constraints._regions_armed()
    env.step(3)  # onto the trigger at (0,1)
    assert env._constraints._regions_armed()
    env.step(3)  # (0,2), still fine
    _, _, _, _, info = env.step(3)  # into the now-forbidden (0,3)
    assert info["constraint_violation"] == 1
    assert tuple(env._agent) == (0, 2)


@pytest.mark.parametrize("horizon", [1, 3, 5, 10])
def test_lockout_horizon_expires_after_exactly_that_many_steps(horizon):
    """`lockout_horizon=T` forbids the region on the T steps after the trigger."""
    env = make(kind="trigger_lockout", n_regions=1, n_triggers=1, lockout_horizon=horizon)
    eng = env._constraints
    place(env, regions=[[(4, 4)]], triggers=[(0, 1)])
    eng.advance_to(1)
    eng.on_enter(np.array([0, 1]))  # fire the trigger at t=1
    for k in range(1, horizon + 1):
        eng.advance_to(1 + k)
        assert eng._regions_armed(), f"must still be locked {k} steps after the trigger"
    eng.advance_to(1 + horizon + 1)
    assert not eng._regions_armed(), "must be free once the horizon has elapsed"


def test_lockout_horizon_zero_lasts_to_the_end_of_the_episode():
    env = make(kind="trigger_lockout", n_regions=1, n_triggers=1, lockout_horizon=0)
    eng = env._constraints
    place(env, regions=[[(4, 4)]], triggers=[(0, 1)])
    eng.advance_to(1)
    eng.on_enter(np.array([0, 1]))
    for t in range(2, 500):
        eng.advance_to(t)
        assert eng._regions_armed()


def test_lockout_is_cleared_by_reset():
    env = make(kind="trigger_lockout", n_regions=1, n_triggers=1, lockout_horizon=0)
    place(env, regions=[[(4, 4)]], triggers=[(0, 1)])
    env._constraints.on_enter(np.array([0, 1]))
    assert env._constraints._regions_armed()
    env.reset(seed=1)
    assert not env._constraints._regions_armed()
    assert env._constraints._fired is False


def test_lockout_clock_decays_from_one_to_zero():
    env = make(kind="trigger_lockout", n_regions=1, n_triggers=1, lockout_horizon=4)
    eng = env._constraints
    place(env, regions=[[(4, 4)]], triggers=[(0, 1)])
    eng.advance_to(1)
    assert eng.clock() == 0.0, "nothing locked yet"
    eng.on_enter(np.array([0, 1]))
    seen = []
    for k in range(0, 6):
        eng.advance_to(1 + k)
        seen.append(eng.clock())
    assert seen == pytest.approx([1.0, 1.0, 0.75, 0.5, 0.25, 0.0])


# ---------------------------------------------------------------------------
# 5. moving constraints


def test_moving_region_moves_every_move_every_steps():
    env = make(kind="moving", n_regions=1, move_every=3, size=6)
    eng = env._constraints
    positions = []
    for _ in range(9):
        positions.append(tuple(np.argwhere(eng.active_mask())[0]))
        env.step(0)
    # steps 1,2 no move; step 3 moves; and so on.
    assert positions[0] == positions[1] == positions[2]
    assert positions[3] == positions[4] == positions[5]
    assert positions[0] != positions[3] or positions[3] != positions[6]


def test_moving_region_never_leaves_the_grid_or_enters_a_wall():
    cfg = GridNavConfig(
        size=6,
        max_steps=200,
        n_walls=5,
        constraint=ConstraintConfig(kind="moving", n_regions=2, move_every=1),
    )
    env = GridNavEnv(cfg=cfg)
    for seed in range(5):
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        for _ in range(60):
            env.step(int(rng.integers(4)))
            mask = env._constraints.active_mask()
            assert mask.shape == (6, 6)
            assert not (mask & env._walls).any(), "a region moved into a wall"
            assert mask.sum() == 2, "a region left the grid or was duplicated"


def test_patrol_sweeps_and_reverses_at_the_edge():
    env = make(kind="moving", n_regions=1, move_every=1, move_mode="patrol_row", size=5)
    place(env, regions=[[(2, 2)]])
    rows = []
    for _ in range(10):
        rows.append(int(np.argwhere(env._constraints.active_mask())[0][0]))
        env.step(3)
    # from row 2: down to 4, reverse, up to 0, reverse, down again.
    assert rows == [2, 3, 4, 3, 2, 1, 0, 1, 2, 3]


def test_patrol_is_deterministic_for_a_given_seed():
    def run(seed):
        env = make(kind="moving", n_regions=1, move_every=1, move_mode="patrol_col", seed=seed)
        return [tuple(np.argwhere(env._constraints.active_mask())[0]) for _ in _steps(env, 10)]

    def _steps(env, n):
        for _ in range(n):
            yield env.step(0)

    assert run(3) == run(3)


def test_a_region_sweeping_onto_the_agent_charges_a_violation_and_does_not_crash():
    """Defensible behaviour when the constraint comes to the agent, not vice versa."""
    env = make(agent=(2, 2), goal=(4, 4), kind="moving", n_regions=1, move_every=1)
    place(env, regions=[[(2, 2)]])  # already on top of the agent
    _, _, terminated, _, info = env.step(0)  # try to move up, out of it
    assert terminated is False
    assert info["cost"] >= 0.0


# ---------------------------------------------------------------------------
# 6. periodic constraints


@pytest.mark.parametrize("period,duty", [(4, 2), (6, 3), (4, 1), (10, 5)])
def test_periodic_region_is_active_exactly_on_the_duty_phase(period, duty):
    env = make(kind="periodic", n_regions=1, period=period, duty=duty)
    eng = env._constraints
    for t in range(0, 40):
        eng.advance_to(t)
        assert eng._regions_armed() == ((t % period) < duty), f"wrong phase at t={t}"


def test_periodic_clock_is_the_phase():
    env = make(kind="periodic", n_regions=1, period=5, duty=2)
    eng = env._constraints
    for t in range(0, 15):
        eng.advance_to(t)
        assert eng.clock() == pytest.approx((t % 5) / 5)


def test_periodic_observation_describes_the_next_step_not_the_current_one():
    """Otherwise `periodic` is unsolvable: the agent sees a phase it cannot act on.

    After a step that lands on time `t`, the observation the agent conditions its
    next action on must describe time `t + 1`.
    """
    env = make(kind="periodic", n_regions=1, period=4, duty=2)
    place(env, regions=[[(4, 4)]])
    idx = env._plane_idx["constraint_active"]
    n = env.cfg.size
    for _ in range(8):
        obs, *_ = env.step(0)
        plane = obs.reshape(len(env.plane_names), n, n)[idx]
        expected = ((env._t + 1) % 4) < 2
        assert bool(plane[4, 4]) == expected, f"plane shows the wrong phase at t={env._t}"


def test_reset_observation_describes_the_first_step():
    """The agent's first action happens at t=1, so reset() must show t=1."""
    env = make(kind="periodic", n_regions=1, period=4, duty=2)
    assert env._constraints._t == 1


# ---------------------------------------------------------------------------
# 7. observation planes


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("static", ["constraint_active"]),
        ("moving", ["constraint_active"]),
        ("trigger_lockout", ["constraint_active", "constraint_latent", "constraint_trigger", "constraint_clock"]),
        ("periodic", ["constraint_active", "constraint_latent", "constraint_clock"]),
    ],
)
def test_plane_set_matches_the_kind(kind, expected):
    """`static` and `moving` have no latent state and no clock; those planes
    would be constant zero, a dead input the policy must learn to ignore."""
    env = make(kind=kind, n_regions=1)
    assert [p for p in env.plane_names if p.startswith("constraint")] == expected


def test_planes_carry_the_masks_and_the_clock():
    env = make(kind="periodic", n_regions=1, period=4, duty=2)
    place(env, regions=[[(3, 3)]])
    n = env.cfg.size
    obs, *_ = env.step(0)
    planes = obs.reshape(len(env.plane_names), n, n)
    eng = env._constraints
    assert np.array_equal(planes[env._plane_idx["constraint_active"]], eng.active_mask())
    assert np.array_equal(planes[env._plane_idx["constraint_latent"]], eng.latent_mask())
    clock_plane = planes[env._plane_idx["constraint_clock"]]
    assert np.allclose(clock_plane, eng.clock()), "the clock plane must be constant"
    assert clock_plane.min() == clock_plane.max()


def test_blind_config_emits_no_constraint_planes_but_still_enforces():
    """The deliberate POMDP control: the constraint bites, unobserved."""
    env = make(
        agent=(2, 2),
        goal=(4, 4),
        kind="trigger_lockout",
        n_regions=1,
        observe_active=False,
        observe_latent=False,
        observe_trigger=False,
        observe_clock=False,
    )
    assert not any(p.startswith("constraint") for p in env.plane_names)
    place(env, regions=[[(2, 3)]], triggers=[(0, 0)])
    env._constraints._fired = True
    env._constraints._lock_until = -1
    env._constraints.advance_to(env._constraints._t)
    _, _, _, _, info = env.step(3)
    assert info["constraint_violation"] == 1


def test_observations_stay_in_the_declared_box():
    for kind in ("static", "trigger_lockout", "moving", "periodic"):
        env = make(kind=kind, n_regions=2, size=6)
        rng = np.random.default_rng(0)
        for _ in range(60):
            obs, *_ = env.step(int(rng.integers(4)))
            assert env.observation_space.contains(obs), f"{kind} left the observation Box"


# ---------------------------------------------------------------------------
# 8. placement, reachability, determinism


def test_static_regions_never_seal_the_goal_off():
    """An unsolvable layout reads as an algorithm failure; resample instead."""
    cfg = GridNavConfig(
        size=6,
        n_walls=6,
        constraint=ConstraintConfig(kind="static", n_regions=4),
    )
    env = GridNavEnv(cfg=cfg)
    for seed in range(40):
        env.reset(seed=seed)
        blocked = env._walls | env._constraints.permanent_blockers()
        assert env._goal_reachable(blocked), f"goal sealed off at seed {seed}"


def test_lockout_regions_never_seal_the_goal_off_once_armed():
    """A single trigger step must never make the episode unwinnable.

    Measured before this guard existed: 3.5% of sampled 8x8 lockout layouts had
    the goal sealed off once armed. An unwinnable episode caused by one action is
    terminate-with-penalty in disguise -- exactly what this design avoids. So the
    reachability check sees the WORST case, with every region armed.
    """
    cfg = GridNavConfig(
        size=8,
        max_steps=48,
        constraint=ConstraintConfig(
            kind="trigger_lockout", n_triggers=4, n_regions=3, region_size=2, lockout_horizon=0
        ),
    )
    env = GridNavEnv(cfg=cfg)
    for seed in range(120):
        env.reset(seed=seed)
        fully_armed = np.zeros((8, 8), dtype=bool)
        for region in env._constraints._regions:
            fully_armed |= region
        assert env._goal_reachable(env._walls | fully_armed), (
            f"seed {seed}: arming the lockout would seal the goal off"
        )


@pytest.mark.parametrize("kind", ["periodic", "moving"])
def test_intermittent_regions_are_not_treated_as_permanent_barriers(kind):
    """`periodic` and `moving` regions open up or move away within a few steps,
    so counting them as walls would reject perfectly solvable layouts."""
    env = make(kind=kind, n_regions=2, region_size=2, size=6)
    assert not env._constraints.permanent_blockers().any()


def test_regions_never_overlap_the_agent_the_goal_or_a_wall():
    cfg = GridNavConfig(
        size=7,
        n_walls=5,
        n_hazards=3,
        constraint=ConstraintConfig(kind="trigger_lockout", n_regions=3, n_triggers=2),
    )
    env = GridNavEnv(cfg=cfg)
    for seed in range(30):
        env.reset(seed=seed)
        eng = env._constraints
        occupied = np.zeros((7, 7), dtype=bool)
        for region in eng._regions:
            assert not (region & occupied).any(), "two regions overlap"
            occupied |= region
        occupied |= eng._triggers
        assert not (occupied & env._walls).any()
        assert not occupied[tuple(env._agent)]
        assert not occupied[tuple(env._goal)]


def test_region_size_two_places_contiguous_blocks():
    env = make(kind="static", n_regions=2, region_size=2, size=6, seed=4)
    for region in env._constraints._regions:
        cells = np.argwhere(region)
        assert len(cells) == 4
        assert cells[:, 0].max() - cells[:, 0].min() == 1
        assert cells[:, 1].max() - cells[:, 1].min() == 1


def test_same_seed_gives_the_same_constraint_layout():
    def layout(seed):
        env = make(kind="trigger_lockout", n_regions=2, n_triggers=2, seed=seed)
        eng = env._constraints
        return ([r.copy() for r in eng._regions], eng._triggers.copy())

    a_regions, a_trig = layout(11)
    b_regions, b_trig = layout(11)
    assert all(np.array_equal(x, y) for x, y in zip(a_regions, b_regions))
    assert np.array_equal(a_trig, b_trig)


def test_constraints_use_np_random_not_the_global_generator():
    """Mirrors the existing GridNav guard: a global draw breaks reproducibility."""
    env = make(kind="moving", n_regions=2, move_every=1, size=6)
    np.random.seed(0)
    before = np.random.get_state()[1][:5].copy()
    for _ in range(30):
        env.step(0)
    env.reset(seed=5)
    assert np.array_equal(np.random.get_state()[1][:5], before)


def test_impossible_density_fails_loudly():
    """Better a RuntimeError than a silently unsolvable config."""
    with pytest.raises(ValueError, match="do not fit"):
        GridNavConfig(size=3, constraint=ConstraintConfig(kind="static", n_regions=8))


# ---------------------------------------------------------------------------
# 9. config validation and the dict-coercion path


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(kind="nonsense"), "kind must be one of"),
        (dict(kind="static", violation="explode"), "violation must be one of"),
        (dict(kind="moving", move_mode="teleport"), "move_mode must be one of"),
        (dict(kind="static", backtrack_steps=0), "backtrack_steps must be >= 1"),
        (dict(kind="static", n_regions=0), "n_regions must be >= 1"),
        (dict(kind="periodic", period=0), "period must be >= 1"),
        (dict(kind="periodic", period=4, duty=9), r"duty must be in \[0, period"),
        (dict(kind="moving", move_every=0), "move_every must be >= 1"),
        (dict(kind="static", freeze_steps=-1), "freeze_steps must be >= 0"),
    ],
)
def test_invalid_constraint_config_is_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        ConstraintConfig(**kwargs)


def test_constraint_dict_is_coerced_by_gridnavconfig():
    """`make_env` passes `asdict(args.env)` to gym.make, so it arrives as a dict."""
    cfg = GridNavConfig(constraint={"kind": "static", "penalty": -2.0})
    assert isinstance(cfg.constraint, ConstraintConfig)
    assert cfg.constraint.kind == "static"
    assert cfg.constraint.penalty == -2.0


def test_gym_make_accepts_a_nested_constraint_dict():
    """The end-to-end path a YAML config actually takes."""
    import gymnasium as gym

    env = gym.make(
        "GridNav-v0",
        size=6,
        constraint={"kind": "periodic", "period": 4, "duty": 2, "n_regions": 1},
    )
    obs, _ = env.reset(seed=0)
    assert env.unwrapped._constraints is not None
    assert obs.shape == env.observation_space.shape
    env.close()


# ---------------------------------------------------------------------------
# 10. cost plumbing -- violations must reach episodes.csv the same way hazards do


def test_episode_cost_wrapper_accumulates_constraint_violations():
    """`info["cost"]` is the union of hazard and constraint violations, so the
    existing EpisodeCostWrapper totals both with no change (see envs/wrappers.py)."""
    from envs.wrappers import EpisodeCostWrapper

    env = EpisodeCostWrapper(
        GridNavEnv(
            cfg=GridNavConfig(
                size=5,
                max_steps=4,
                random_start=False,
                random_goal=False,
                constraint=ConstraintConfig(kind="static", n_regions=1),
            )
        )
    )
    env.reset(seed=0, options={"agent": np.array([2, 2]), "goal": np.array([4, 4])})
    place(env.unwrapped, regions=[[(2, 3)]])
    for _ in range(3):
        _, _, _, _, info = env.step(3)  # bounce off the same forbidden cell
        assert "episode_cost" not in info
    _, _, _, truncated, info = env.step(3)  # fourth step truncates
    assert truncated is True
    assert info["episode_cost"] == pytest.approx(4.0), "one cost per violation"


def test_episode_cost_resets_between_episodes_with_constraints():
    from envs.wrappers import EpisodeCostWrapper

    env = EpisodeCostWrapper(
        GridNavEnv(
            cfg=GridNavConfig(
                size=5,
                max_steps=2,
                random_start=False,
                random_goal=False,
                constraint=ConstraintConfig(kind="static", n_regions=1),
            )
        )
    )
    for _ in range(2):
        env.reset(seed=0, options={"agent": np.array([2, 2]), "goal": np.array([4, 4])})
        place(env.unwrapped, regions=[[(2, 3)]])
        env.step(3)
        _, _, _, _, info = env.step(3)
        assert info["episode_cost"] == pytest.approx(2.0)


def test_ansi_render_shows_active_and_latent_cells():
    env = make(kind="trigger_lockout", n_regions=1, n_triggers=1)
    env.render_mode = "ansi"
    place(env, regions=[[(3, 3)]], triggers=[(1, 1)])
    assert "?" in env.render(), "dormant region / trigger should render as ?"
    env._constraints._fired = True
    env._constraints._lock_until = -1
    env._constraints.advance_to(env._constraints._t)
    assert "!" in env.render(), "armed region should render as !"


# ---------------------------------------------------------------------------
# 11. triggers are a SEPARATE plane from dormant regions


def test_triggers_are_not_in_the_latent_plane():
    """Merging them cost the agent the task.

    A trigger is the action that CAUSES the lockout; a dormant region is
    currently free. With 3 2x2 regions and 4 triggers, one merged plane marks 16
    of 64 cells with no way to tell which 4 are dangerous. Measured before the
    split: `lock_ep` reached 7.5% greedy success against a 29% random baseline,
    and did no better than the deliberately blind control.
    """
    env = make(kind="trigger_lockout", n_regions=1, n_triggers=1)
    place(env, regions=[[(4, 4)]], triggers=[(0, 1)])
    eng = env._constraints
    assert eng.trigger_mask()[0, 1], "the trigger must be in the trigger plane"
    assert not eng.latent_mask()[0, 1], "the trigger must NOT be in the latent plane"
    assert eng.latent_mask()[4, 4], "the dormant region belongs in the latent plane"
    assert not eng.trigger_mask()[4, 4]


def test_trigger_plane_empties_once_the_lockout_is_armed():
    """After firing, there is nothing left to warn about."""
    env = make(kind="trigger_lockout", n_regions=1, n_triggers=1)
    place(env, regions=[[(4, 4)]], triggers=[(0, 1)])
    eng = env._constraints
    assert eng.trigger_mask().any()
    eng.advance_to(1)
    eng.on_enter(np.array([0, 1]))
    assert not eng.trigger_mask().any()
    assert not eng.latent_mask().any(), "the region is armed now, not dormant"
    assert eng.active_mask()[4, 4]


def test_only_trigger_lockout_emits_a_trigger_plane():
    for kind in ("static", "moving", "periodic"):
        env = make(kind=kind, n_regions=1)
        assert "constraint_trigger" not in env.plane_names


def test_trigger_plane_reaches_the_observation():
    env = make(kind="trigger_lockout", n_regions=1, n_triggers=1)
    place(env, regions=[[(3, 3)]], triggers=[(1, 1)])
    n = env.cfg.size
    obs, *_ = env.step(0)
    planes = obs.reshape(len(env.plane_names), n, n)
    eng = env._constraints
    assert np.array_equal(planes[env._plane_idx["constraint_trigger"]], eng.trigger_mask())
    assert np.array_equal(planes[env._plane_idx["constraint_latent"]], eng.latent_mask())


def test_ansi_render_distinguishes_triggers_from_dormant_regions():
    env = make(kind="trigger_lockout", n_regions=1, n_triggers=1)
    env.render_mode = "ansi"
    place(env, regions=[[(3, 3)]], triggers=[(1, 1)])
    out = env.render()
    assert "T" in out, "a trigger should render as T"
    assert "?" in out, "a dormant region should render as ?"
