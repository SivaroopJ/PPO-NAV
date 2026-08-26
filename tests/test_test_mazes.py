"""The generated Track B maze bank.

`ppo_sr/test_mazes.py` is machine-written, so the risk is not a typo -- it is that the
generator's guarantees quietly stop holding while the file still looks fine. Each test
below re-derives one of those guarantees from the shipped grids rather than trusting the
comment header.

The expensive one (replaying the planner in MuJoCo on every pair) is marked `slow`: it is
the guarantee that actually matters, and it is also the one that costs minutes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

test_mazes = pytest.importorskip(
    "ppo_sr.test_mazes",
    reason="bank not generated; run scripts/make_test_mazes.py",
)
from ppo_sr.test_mazes import (  # noqa: E402
    FAMILY, HORIZON, MAZES, SPLIT, TIER, TRAP, maze_map, split,
)

NAMES = sorted(MAZES)


def _grid(name):
    """0/1 occupancy, with the r/g markers read back as free cells."""
    m = maze_map(name)
    return np.array([[1 if str(v) == "1" else 0 for v in row] for row in m])


def _markers(name, ch):
    m = maze_map(name)
    return [(r, c) for r, row in enumerate(m) for c, v in enumerate(row) if str(v) == ch]


# ------------------------------------------------------------------ 1. the split
def test_split_is_by_map_and_partitions_the_bank():
    """Splitting by transition or by episode would leak a test map's geometry into
    training, and the headline Track B number is precisely 'success on maps never seen'."""
    parts = [set(SPLIT[s]) for s in ("train", "val", "test")]
    assert set().union(*parts) == set(NAMES)
    assert sum(len(p) for p in parts) == len(NAMES), "a maze appears in two splits"
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert not parts[a] & parts[b]


def test_every_split_spans_the_difficulty_range():
    """A test split that happened to be all-easy would make the generalisation number
    meaningless without anything looking wrong."""
    for s in ("train", "val", "test"):
        tiers = {TIER[m] for m in SPLIT[s]}
        assert len(tiers) >= 2, f"{s} split covers only {tiers}"


def test_split_rejects_an_unknown_name():
    with pytest.raises(ValueError):
        split("holdout")
    with pytest.raises(ValueError):
        maze_map("no_such_maze")


# --------------------------------------------------------------- 2. the geometry
@pytest.mark.parametrize("name", NAMES)
def test_maze_is_enclosed_and_connected(name):
    g = _grid(name)
    assert g[0, :].all() and g[-1, :].all() and g[:, 0].all() and g[:, -1].all(), \
        "the border must be solid or the ball leaves the maze"
    free = [(r, c) for r in range(g.shape[0]) for c in range(g.shape[1]) if not g[r, c]]
    seen, stack = {free[0]}, [free[0]]
    while stack:
        r, c = stack.pop()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (r + dr, c + dc)
            if (0 <= n[0] < g.shape[0] and 0 <= n[1] < g.shape[1]
                    and not g[n] and n not in seen):
                seen.add(n)
                stack.append(n)
    assert len(seen) == len(free), f"{name} has {len(free) - len(seen)} unreachable cells"


@pytest.mark.parametrize("name", NAMES)
def test_markers_are_present_and_sit_on_free_cells(name):
    r_cells, g_cells = _markers(name, "r"), _markers(name, "g")
    assert r_cells, f"{name} has no reset cell"
    assert g_cells, f"{name} has no goal cell"
    assert not (set(r_cells) & set(g_cells)), "a cell cannot be both r and g here"
    g = _grid(name)
    for cell in r_cells + g_cells:
        assert not g[cell], "a marker landed on a wall"


def test_the_bank_is_genuinely_varied():
    """The whole point of eight structural families rather than random wall density.
    A bank that collapsed to one family would look fine and discriminate nothing."""
    fams = {FAMILY[m] for m in NAMES}
    assert len(fams) >= 6, f"only {len(fams)} families present: {sorted(fams)}"
    shapes = {(len(MAZES[m]), len(MAZES[m][0])) for m in NAMES}
    assert len(shapes) >= 4, f"only {len(shapes)} distinct sizes"
    assert len({TIER[m] for m in NAMES}) == 3, "the bank must span all three tiers"


def test_no_two_mazes_are_the_same_grid():
    seen = {}
    for n in NAMES:
        key = _grid(n).tobytes()
        assert key not in seen, f"{n} duplicates {seen[key]}"
        seen[key] = n


def test_some_mazes_carry_a_real_decoy():
    """Sibling Rivalry exists to escape a local optimum of the distance reward. If no
    maze in the bank has one, the SR-vs-PPO comparison cannot show anything -- and it
    would fail SILENTLY, as a null result rather than an error."""
    trapped = [n for n in NAMES if TRAP[n] >= 2.0]
    assert len(trapped) >= 8, (
        f"only {len(trapped)} mazes have a trap ratio >= 2.0; the bank cannot "
        f"discriminate PPO from PPO-SR"
    )
    assert max(TRAP.values()) >= 4.0, "no maze is as trapped as Track A's `hard` (5.3x)"


def test_maze_map_hands_out_a_copy():
    """`gym.make` stores the kwarg on the env spec and PointMaze reads it on every
    construction, so a shared list would let one caller mutate the definition for every
    later env in the process."""
    a, b = maze_map(NAMES[0]), maze_map(NAMES[0])
    assert a == b and a is not b and a[0] is not b[0]
    a[1][1] = "MUTATED"
    assert maze_map(NAMES[0])[1][1] != "MUTATED"


# ------------------------------------------------------- 3. the expert guarantee
@pytest.mark.slow
@pytest.mark.parametrize("name", SPLIT["test"])
def test_the_planner_solves_every_test_map_collision_free(name):
    """The guarantee the whole bank rests on: if the expert cannot solve a map cleanly,
    that map is not a benchmark, and any BC trained on it is learning from failures."""
    import gymnasium as gym
    import gymnasium_robotics  # noqa: F401

    from envs.adapters import adapt_observations
    from envs.planner import ControllerConfig, MazePlanner, PlannerConfig, PlannerPolicy

    gym.register_envs(gymnasium_robotics)
    env = adapt_observations(gym.make("PointMaze_Large-v3", maze_map=maze_map(name),
                                      continuing_task=False, max_episode_steps=HORIZON))
    u = env.unwrapped
    pol = PlannerPolicy(
        MazePlanner(u.maze, boxes=None,
                    cfg=PlannerConfig(clearance_weight=4.0, prefer_clearance=0.45)),
        ControllerConfig(speed=10.0, lookahead=0.7))
    fails, contacts_total = [], 0
    for i in range(12):
        obs, _ = env.reset(seed=770000 + i)
        pol.reset()
        contacts = 0
        while True:
            obs, _r, term, trunc, _ = env.step(np.asarray(pol.act(obs), np.float32))
            contacts += int(u.data.ncon > 1)
            if term or trunc:
                break
        d = float(np.linalg.norm(u.data.qpos[:2] - np.asarray(u.goal, float)))
        contacts_total += contacts
        if d > 0.45:
            fails.append(round(d, 2))
    env.close()
    assert not fails, f"{name}: planner failed on {len(fails)}/12 (final distances {fails})"
    assert contacts_total == 0, f"{name}: planner made {contacts_total} wall contacts"
