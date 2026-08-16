"""The specification for `info["shortest_path"]` and the BFS it comes from.

Why this file exists: `scripts/eval.py` computed its optimality oracle from
`info["manhattan"]`, which ignores walls and forbidden regions. On every
constrained config that assumes a straight path through cells the agent may not
enter, so the oracle return is too high and every `optimality` figure in
`RESULTS_CONSTRAINTS.md` is inflated in magnitude by an unknown amount. Success
and cost were never affected -- this is a measurement bug, not a training one.

The load-bearing test is `test_bfs_distance_equals_manhattan_when_nothing_is_in
_the_way`: with no walls and no constraints the two must agree EXACTLY at every
reset, which is what pins the refactor of `_goal_reachable` into `_bfs_dist`.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

import envs  # noqa: F401
from envs.constraints import ConstraintConfig
from envs.grid_nav import GridNavConfig, GridNavEnv

ROOT = Path(__file__).resolve().parent.parent


def _config_env_block(name: str) -> dict:
    raw = yaml.safe_load((ROOT / "configs" / name).read_text()) or {}
    return raw.get("env", {}) or {}


# ---------------------------------------------------------------------------
# 1. BFS == manhattan exactly when nothing blocks the way


def test_bfs_distance_equals_manhattan_when_nothing_is_in_the_way():
    """The single assertion that pins the refactor. `gridnav_c_none` is the
    control config: no walls, no hazards, no constraints, so every Manhattan
    path is legal and the two distances cannot differ."""
    cfg = GridNavConfig(**_config_env_block("gridnav_c_none.yaml"))
    assert cfg.n_walls == 0 and cfg.n_hazards == 0 and not cfg.constraint.enabled
    env = GridNavEnv(cfg=cfg)
    for seed in range(200):
        _, info = env.reset(seed=seed)
        assert info["shortest_path"] == info["manhattan"], f"seed {seed}"


def test_bfs_distance_equals_manhattan_at_every_step_too():
    """Not just at reset: the info dict is emitted on every step."""
    cfg = GridNavConfig(**_config_env_block("gridnav_c_none.yaml"))
    env = GridNavEnv(cfg=cfg)
    rng = np.random.default_rng(0)
    for ep in range(30):
        env.reset(seed=ep)
        for _ in range(cfg.resolved_max_steps):
            _, _, term, trunc, info = env.step(int(rng.integers(4)))
            assert info["shortest_path"] == info["manhattan"]
            if term or trunc:
                break


# ---------------------------------------------------------------------------
# 2. ... and is strictly longer when something is


def test_a_wall_makes_the_shortest_path_longer_than_manhattan():
    """A vertical wall with one gap: the agent must detour through the gap.

        . . # . .        agent (0,0), goal (0,4), wall column c=2 except row 4
        . . # . .        manhattan = 4, real path = 0,0 -> (4,0..4) -> (0,4) = 12
    """
    walls = [(r, 2) for r in range(4)]
    env = GridNavEnv(cfg=GridNavConfig(size=5, n_walls=4))
    _, info = env.reset(seed=0, options={"agent": (0, 0), "goal": (0, 4), "walls": walls})
    assert info["manhattan"] == 4
    assert info["shortest_path"] == 12


def test_a_forbidden_region_makes_the_shortest_path_longer():
    """The oracle must route around the constraint, not through it.

    A 1-cell corridor is the cleanest case: the region sits in the only gap of a
    wall, so the detour is forced by the CONSTRAINT rather than by the walls.
    """
    walls = [(r, 2) for r in range(4)]  # gap at (4, 2)
    cfg = GridNavConfig(
        size=5, n_walls=4, constraint=ConstraintConfig(kind="static", n_regions=1)
    )
    env = GridNavEnv(cfg=cfg)
    env.reset(seed=0, options={"agent": (0, 0), "goal": (0, 4), "walls": walls})
    # Plug the gap by hand -- _reset_constraints would refuse this layout, and
    # refusing it is the behaviour tested in test_constraints.py.
    region = np.zeros((5, 5), dtype=bool)
    region[4, 2] = True
    env._constraints._regions = [region]
    env._constraints._recompute_active()
    env._dist_cache.clear()

    info = env._get_info()
    assert info["manhattan"] == 4
    assert info["shortest_path"] == -1, "the only legal route is sealed"

    # Open the gap one row up and the detour becomes finite again.
    region[:] = False
    region[3, 2] = True
    env._constraints._recompute_active()
    assert env._get_info()["shortest_path"] == 12


def test_unreachable_reads_as_minus_one_not_none():
    """gymnasium's vector info aggregation promotes a None to a dtype=object
    array, which is both slow and a shape surprise downstream. -1 is the signal."""
    env = GridNavEnv(cfg=GridNavConfig(size=5, n_walls=3))
    _, info = env.reset(
        seed=0, options={"agent": (0, 0), "goal": (0, 2), "walls": [(0, 1), (1, 1), (1, 0)]}
    )
    assert info["shortest_path"] == -1
    assert isinstance(info["shortest_path"], int)


def test_the_agents_own_cell_is_always_passable():
    """A `penalty_only` agent stands INSIDE a forbidden region. It can still
    leave, so the distance must be finite rather than reading as sealed in."""
    cfg = GridNavConfig(
        size=5,
        constraint=ConstraintConfig(kind="static", n_regions=1, violation="penalty_only"),
    )
    env = GridNavEnv(cfg=cfg)
    env.reset(seed=0, options={"agent": (2, 2), "goal": (4, 4)})
    region = np.zeros((5, 5), dtype=bool)
    region[2, 2] = True  # the agent is standing on it
    env._constraints._regions = [region]
    env._constraints._recompute_active()
    assert env._get_info()["shortest_path"] == 4


# ---------------------------------------------------------------------------
# 3. the refactor did not change reachability, which the resampler depends on


def test_goal_reachable_still_agrees_with_bfs_dist():
    cfg = GridNavConfig(size=8, n_walls=10)
    env = GridNavEnv(cfg=cfg)
    for seed in range(50):
        env.reset(seed=seed)
        blocked = env._walls
        assert env._goal_reachable(blocked) == (env._bfs_dist(blocked) is not None)


def test_bfs_dist_is_none_when_an_endpoint_is_blocked():
    """The semantics `_reset_constraints` relies on: a region ON the goal is not
    a reachable layout, however short the path to it looks."""
    env = GridNavEnv(cfg=GridNavConfig(size=5))
    env.reset(seed=0, options={"agent": (0, 0), "goal": (0, 2)})
    blocked = np.zeros((5, 5), dtype=bool)
    assert env._bfs_dist(blocked) == 2
    blocked[0, 2] = True
    assert env._bfs_dist(blocked) is None
    blocked[:] = False
    blocked[0, 0] = True
    assert env._bfs_dist(blocked) is None


def test_distance_field_cache_cannot_go_stale():
    """The cache key is (goal, blocker mask), which between them determine the
    field -- so moving the GOAL must produce a different answer, not a hit."""
    env = GridNavEnv(cfg=GridNavConfig(size=5, goal_move_every=1))
    env.reset(seed=0, options={"agent": (0, 0), "goal": (0, 4)})
    first = env._get_info()["shortest_path"]
    env._goal = np.array([4, 4], dtype=np.int64)
    assert env._get_info()["shortest_path"] != first


# ---------------------------------------------------------------------------
# 4. eval.py prefers it, and falls back


def _eval_module():
    sys.path.insert(0, str(ROOT / "scripts"))
    import eval as eval_mod

    return eval_mod


def test_eval_uses_the_shortest_path_oracle_and_says_so():
    eval_mod = _eval_module()
    args = eval_mod.EvalArgs(
        policy="random", env_id="GridNav-v0", episodes=40, seed=0, quiet=True
    )
    args.env = GridNavConfig(size=5, n_walls=6)
    result = eval_mod.evaluate(args)
    # "+manhattan" appears when some layout sealed the goal off entirely -- 6
    # walls on a 5x5 does that occasionally, and walls (unlike constraints) are
    # sampled without a reachability check. The point is that the BFS oracle is
    # the one being used wherever it is defined.
    assert "shortest_path" in result["oracle_metric"].split("+")

    # The same measurement against the old oracle: a legal path is never shorter
    # than the Manhattan one, and step_penalty is negative, so the honest oracle
    # return is <= the inflated one. Equality would mean the walls never mattered.
    env = GridNavEnv(cfg=args.env)
    manhattan_oracle = []
    for ep in range(40):
        _, info = env.reset(seed=ep)
        manhattan_oracle.append(1.0 + (-0.01) * info["manhattan"])
    assert result["oracle_mean_return"] < float(np.mean(manhattan_oracle))


def test_eval_falls_back_to_manhattan_for_an_env_without_the_key():
    """Old checkpoints, and any env whose info dict predates this change."""
    eval_mod = _eval_module()

    class _NoShortestPath(GridNavEnv):
        def _get_info(self, *a, **kw):
            info = super()._get_info(*a, **kw)
            info.pop("shortest_path")
            return info

    import gymnasium as gym

    gym.register(id="GridNavNoSP-v0", entry_point=_NoShortestPath, max_episode_steps=None)
    args = eval_mod.EvalArgs(
        policy="random", env_id="GridNavNoSP-v0", episodes=20, seed=0, quiet=True
    )
    args.env = GridNavConfig(size=5)
    result = eval_mod.evaluate(args)
    assert result["oracle_metric"] == "manhattan"
    assert "optimality_ratio" in result


@pytest.mark.parametrize("size", [5, 8])
def test_bfs_is_cheap_enough_to_run_every_step(size):
    """It runs once per `_get_info`, i.e. once per env step of every training
    run. The cache means one BFS per episode in the common case; this is the
    guard against someone re-introducing the 449 us numpy-indexed version."""
    import time

    env = GridNavEnv(cfg=GridNavConfig(size=size, n_walls=4))
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    started = time.perf_counter()
    steps = 2000
    for _ in range(steps):
        _, _, term, trunc, _ = env.step(int(rng.integers(4)))
        if term or trunc:
            env.reset()
    per_step_us = (time.perf_counter() - started) / steps * 1e6
    assert per_step_us < 250, f"{per_step_us:.0f} us/step -- the info BFS regressed"
