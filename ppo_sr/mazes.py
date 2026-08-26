"""The three maze layouts for the Sibling Rivalry comparison.

WHY THESE MAPS AND NOT THE STOCK ONES
-------------------------------------
`PointMaze_{Open,Medium,Large}-v3` sample the reset cell AND the goal cell uniformly
from every free cell. That is right for the week-3 generalisation work and wrong here:
the effect this experiment exists to measure is a LOCAL OPTIMUM of the distance-to-goal
reward, and a local optimum is a property of a (start, goal) PAIR. Averaged over
thousands of pairs it is diluted into invisibility.

Each map below therefore carries exactly one `r` and one `g` marker, which collapses
`maze.unique_reset_locations` / `unique_goal_locations` to a single cell each. PointMaze
still jitters both by +-0.25, so the task is stochastic but not diffuse. The markers are
LOWERCASE (`gymnasium_robotics.envs.maze.maps.RESET == "r"`, `GOAL == "g"`) and are
imported rather than hardcoded, so a library change breaks loudly at import.

WHAT THE LADDER CONTROLS FOR
----------------------------
All three maps are 8 columns wide with the start and goal in the same corners, so the
STRAIGHT-LINE distance is identical and the shortest feasible route and the optimal
traversal time are nearly so. Measured -- geodesic via
`MazePlanner(cfg=PlannerConfig(clearance_weight=0.0))`, traversal via the geometric
`PlannerPolicy`, 8 seeds:

    map      size  euclid(s0,g)  geodesic  detour   planner steps  success
    easy     5x8       5.39        5.82    1.08x      94 - 107       8/8
    medium   5x8       5.39        6.42    1.19x     114 - 123       8/8
    hard     7x8       5.39        6.32    1.17x     119 - 129       8/8

Difficulty is therefore NOT "further away" or "less time". The only thing that varies is
the obstacle structure, and specifically whether a DECOY exists:

    map      decoy tip     euclid to g   geodesic to g   trap ratio
    medium   (2.5,  1.0)      2.00            3.25          1.6x
    hard     (2.5,  2.0)      2.00           10.53          5.3x

On HARD the top corridor runs the full width with a solid wall beneath it. Walking it
decreases the straight-line distance to the goal MONOTONICALLY, from 5.39 at the start
to 2.00 at the dead end -- and from there the shortest feasible route is 10.53, so
escaping costs five cells of INCREASING straight-line distance before the agent may
descend. A policy maximising -d(s_T, g) parks at the tip. That is the failure mode of
Trott et al. Figure 3 ("the agent consistently learns to exploit the corridor at the top
of the maze but never reaches the goal"), reproduced on our environment.

MEDIUM's pillar field forces the same weaving through one-cell passages but its worst
dead end is only a 1.6x trap, and EASY is an open room where Euclidean and geodesic
shaping are near-interchangeable (1.08x). EASY is the control: an arm that fails there
has a problem unrelated to the local optimum.

WHY THE HORIZON IS 250 AND NOT THE PAPER'S 50
---------------------------------------------
This is a material environment difference, not a tuning choice. The paper's 2D point maze
moves the agent by acting on its position directly. PointMaze is a MuJoCo force-controlled
double integrator at `frame_skip=1, timestep=0.01`: a unit action adds ~0.235 to the
velocity per step and position advances by `velocity * 0.01`, so displacement grows only
as ~0.0012 * t^2 and crossing 5.4 world units costs ~90 steps even under bang-bang
control. Measured above: the geometric planner, which is near-optimal by construction,
needs 94-129 steps on these maps. `frame_skip` is hardcoded by `PointEnv` and cannot be
raised through `gym.make`, and shrinking `maze_size_scaling` is not available either --
PointMaze's success radius is hardcoded at 0.45 and does not scale with it, so a smaller
cell would let the goal ball span an adjacent cell.

250 is ~2x the worst planner time on the hardest map, so a failure means "went the wrong
way", not "ran out of time", and it is the SAME on all three maps, which removes horizon
from the list of things that vary across the ladder.

The consequence for SR is real and is stated in `docs/ppo_sr_implementation.md`: at
`gae_lambda = 0.98` the terminal payout reaches t=0 with weight 0.98^249, so credit
assignment leans much harder on the critic here than it does at the paper's horizon of 50.

A TRAP THIS FILE CREATED
------------------------
`envs/continuous_constraints.py::_wall_boxes` used to do `np.asarray(maze.maze_map)`,
which on a marker-containing map yields a STRING array; `grid[r, c] == 1` was then False
everywhere and it returned ZERO walls. The geodesic planner would have planned over an
empty maze -- silently making "geodesic distance" identical to Euclidean distance, which
is the one outcome PPO_SR.md section 5 explicitly forbids. Fixed there; pinned by
`tests/test_ppo_sr.py::test_wall_boxes_sees_walls_through_the_rg_markers`.
"""

from __future__ import annotations

from gymnasium_robotics.envs.maze.maps import GOAL as G
from gymnasium_robotics.envs.maze.maps import RESET as R

# ---------------------------------------------------------------------------- EASY
# One open room, no interior obstacles. Detour ratio 1.08x.
EASY = [
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, R, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, G, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
]

# -------------------------------------------------------------------------- MEDIUM
# A pillar row: three single-cell obstacles leaving one-cell passages between them.
# "Multiple obstacles and narrower passages" (PPO_SR.md section 8) WITHOUT a strong
# dead end -- its worst trap is 1.6x, against HARD's 5.3x.
MEDIUM = [
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, R, 0, 0, 0, 0, 0, 1],
    [1, 0, 1, 0, 1, 0, 1, 1],
    [1, 0, 0, 0, 0, 0, G, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
]

# ---------------------------------------------------------------------------- HARD
# Three horizontal corridors joined ONLY at column 1. The goal sits at the right end of
# the middle one; the top corridor is the decoy (5.3x -- see the module docstring) and
# the bottom corridor is a second, weaker one. From the start the steepest Euclidean
# descent runs right along row 1 into the dead end; the feasible route descends first.
HARD = [
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, R, 0, 0, 0, 0, 0, 1],
    [1, 0, 1, 1, 1, 1, 1, 1],
    [1, 0, 0, 0, 0, 0, G, 1],
    [1, 0, 1, 1, 1, 1, 1, 1],
    [1, 0, 0, 0, 0, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
]

MAZES = {"easy": EASY, "medium": MEDIUM, "hard": HARD}

#: Uniform across the ladder on purpose -- see the module docstring.
HORIZON = 250
HORIZONS = {name: HORIZON for name in MAZES}

#: Dead-end tips in world coordinates, for the tests that pin the local optimum and for
#: `scripts/plot_sr_trajectories.py`'s annotation. Both are the far end of row 1.
DECOY_TIPS = {"medium": (2.5, 1.0), "hard": (2.5, 2.0)}
HARD_DECOY_TIP = DECOY_TIPS["hard"]


def maze_map(name: str) -> list[list]:
    """The `maze_map` kwarg for `gym.make`, by difficulty name."""
    if name not in MAZES:
        raise ValueError(f"unknown maze {name!r}; expected one of {sorted(MAZES)}")
    # A copy: `gym.make` stores the kwarg on the env spec and PointMaze reads it on every
    # construction, so handing out the module-level list would let one caller mutate the
    # definition for every later env in the process.
    return [list(row) for row in MAZES[name]]


def horizon(name: str) -> int:
    if name not in HORIZONS:
        raise ValueError(f"unknown maze {name!r}; expected one of {sorted(HORIZONS)}")
    return HORIZONS[name]
