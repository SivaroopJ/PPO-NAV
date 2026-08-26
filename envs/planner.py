"""Geometric demonstrator for continuous maze navigation.

WHY THIS EXISTS
---------------
Week 3 Phase 1 needs a source of demonstration trajectories. The obvious
candidate -- the SB3 oracle -- was measured in `MD_files/week3/PHASE0_BASELINE.md`
section 7 and REJECTED: it scores 0.433 on PointMaze_Medium and 0.282 on
PointMaze_Large, so most of its trajectories are failures and the successful
remainder is biased toward the easy (reset, goal) pairs. A demonstrator that
merely matches the PPO baseline teaches PPO nothing.

This module is the continuous analogue of GridNav's BFS oracle
(`info["shortest_path"]`). It plans on geometry rather than learning from reward,
so it is near-optimal by construction, it is CONSTRAINT-AWARE by construction, and
it works on a map it has never seen -- which is what Week 3 section 18's random
map families will need.

DESIGN: A COST-TO-GO FIELD, NOT A PER-EPISODE PATH
--------------------------------------------------
Dijkstra runs ONCE per (goal, forbidden geometry) and yields a cost-to-go field
over the whole maze; the path from any start is then steepest descent on that
field. This mirrors `grid_nav.py::_dist_field`, which caches on
`(goal, blocker mask)` for the same reason -- both fully determine the field, so a
cache hit cannot be stale. It matters here because reset positions are continuous
and jittered: a per-episode path would re-run the search thousands of times, while
the field is reused across every start that shares a goal.

CLEARANCE IS IN THE OBJECTIVE, NOT JUST THE FEASIBILITY TEST
------------------------------------------------------------
A shortest path in a maze cuts corners and grazes walls. Phase 0 measured every
UNSOLVED policy -- ours AND the SB3 oracle, on two maps, with no constraint
present -- sitting at 0.103 median wall clearance against a ~0.10 ball radius,
i.e. in contact, while every SOLVED policy sat at 0.32-0.76. Whether hugging
causes failure or merely accompanies it is still open (PHASE0_BASELINE.md 7.2),
but there is no reason to build a demonstrator that hugs: the edge cost here is

    step_length * (1 + clearance_weight * shortfall)

where `shortfall` rises from 0 to 1 as clearance falls from `prefer_clearance` to
the hard minimum. The planner therefore drives down the middle of a corridor and
only accepts a tight passage when there is no alternative.

THIS IS NOT PRIVILEGED INFORMATION LEAKING INTO THE POLICY
-----------------------------------------------------------
The planner reads the maze layout, which the Week 3 brief (section 24) permits --
the environment is fully observable and the layout is available at the current
timestep. What must not happen is the planner's OUTPUT (its cost-to-go, its
waypoints) entering the agent's observation. It does not: this module produces
(observation, action) pairs for behavioural cloning, and the observation it
records is exactly the one the env emits.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from envs.continuous_constraints import _wall_boxes, inside_any

# 8-connected, with the diagonal step lengths that make Dijkstra metrically honest.
_NEIGHBOURS = [
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, np.sqrt(2)), (-1, 1, np.sqrt(2)), (1, -1, np.sqrt(2)), (1, 1, np.sqrt(2)),
]


def _clearance_field(X: np.ndarray, Y: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Exact distance from every grid point to the nearest axis-aligned box.

    Exact rather than a distance transform: the boxes are AABBs, so the
    point-to-box distance has a closed form, and this avoids a scipy dependency
    that is not installed in this venv. Vectorised over boxes; the temporary is
    (n_boxes, H, W), which at 38 wall boxes and a 200x200 grid is ~12 MB.
    """
    if boxes.size == 0:
        return np.full(X.shape, np.inf)
    dx = np.maximum(np.maximum(boxes[:, 0, None, None] - X, X - boxes[:, 2, None, None]), 0.0)
    dy = np.maximum(np.maximum(boxes[:, 1, None, None] - Y, Y - boxes[:, 3, None, None]), 0.0)
    return np.hypot(dx, dy).min(axis=0)


@dataclass
class PlannerConfig:
    resolution: int = 200
    """Grid points per axis. 200 over a ~12-unit map is ~6 cm, fine enough to
    resolve the sub-cell gaps that `continuous_constraints` deliberately leaves."""
    ball_radius: float = 0.10
    """Hard minimum wall clearance. A gap the point mass cannot fit through is
    not a path -- the same reasoning as `zero_cost_path_exists`."""
    prefer_clearance: float = 0.35
    """Clearance above which no penalty is charged. Below it the edge cost rises
    linearly, so the planner centres itself in a corridor when it can."""
    clearance_weight: float = 4.0
    """How much a unit of shortfall costs relative to a unit of distance. 0
    reproduces a plain shortest path."""
    goal_radius: float = 0.45
    """PointMaze's own success threshold (maze_v4.py:382, verified)."""


class MazePlanner:
    """Cost-to-go fields over one maze geometry.

    Construct once per (maze, forbidden boxes); call `cost_to_go(goal)` per goal.
    Fields are cached on the rounded goal, which together with the geometry fixed
    at construction fully determines the field.
    """

    def __init__(self, maze, boxes: np.ndarray | None = None, cfg: PlannerConfig | None = None):
        self.cfg = cfg or PlannerConfig()
        self.boxes = np.zeros((0, 4)) if boxes is None else np.asarray(boxes, float).reshape(-1, 4)
        walls = _wall_boxes(maze)
        n = self.cfg.resolution
        lo_x, hi_x = walls[:, 0].min(), walls[:, 2].max()
        lo_y, hi_y = walls[:, 1].min(), walls[:, 3].max()
        self.xs = np.linspace(lo_x, hi_x, n)
        self.ys = np.linspace(lo_y, hi_y, n)
        self.X, self.Y = np.meshgrid(self.xs, self.ys)

        # Two distinct clearance notions, and conflating them is a real bug that
        # this code had. `wall_clearance` is a HARD feasibility test -- the ball
        # physically cannot overlap a wall. The forbidden boxes are different: they
        # are soft, the ball may pass through, so they must not gate feasibility.
        # But they DO belong in the cost, because a path that runs flush along a
        # forbidden boundary is one tracking excursion away from violating. With
        # the boxes excluded from the preference term the planner produced paths
        # that were legal at every waypoint (0/1420 inside) and still cost 6.5 per
        # episode once tracked, because p95 tracking error is 0.15 and the path had
        # left no margin at all.
        self.wall_clearance = _clearance_field(self.X, self.Y, walls)
        free = self.wall_clearance >= self.cfg.ball_radius
        self.clearance = (
            self.wall_clearance if self.boxes.size == 0
            else np.minimum(self.wall_clearance,
                            _clearance_field(self.X, self.Y, self.boxes))
        )
        # Forbidden regions are NOT inflated: touching the boundary is legal, which
        # is the same convention `zero_cost_path_exists` uses.
        for x0, y0, x1, y1 in self.boxes:
            free &= ~((self.X >= x0) & (self.X <= x1) & (self.Y >= y0) & (self.Y <= y1))
        self.free = free
        self._free_idx = np.argwhere(free)

        # Per-node multiplier, precomputed: 1.0 in open space, rising toward
        # 1 + clearance_weight as the ball is squeezed against a wall.
        short = np.clip(
            (self.cfg.prefer_clearance - self.clearance)
            / max(self.cfg.prefer_clearance - self.cfg.ball_radius, 1e-9),
            0.0, 1.0,
        )
        self.node_cost = 1.0 + self.cfg.clearance_weight * short
        self._cache: dict[tuple, np.ndarray] = {}

    # ------------------------------------------------------------------ grid
    def to_cell(self, xy) -> tuple[int, int]:
        r = int(np.clip(np.searchsorted(self.ys, float(xy[1])), 0, len(self.ys) - 1))
        c = int(np.clip(np.searchsorted(self.xs, float(xy[0])), 0, len(self.xs) - 1))
        return r, c

    def to_xy(self, r: int, c: int) -> np.ndarray:
        return np.array([self.xs[c], self.ys[r]])

    def _nearest_free(self, r: int, c: int) -> tuple[int, int]:
        """Snap onto the free set. A reset can place the ball marginally inside the
        inflated wall band; refusing to plan from there would discard a legal
        episode over a rounding-scale detail."""
        if self.free[r, c]:
            return r, c
        idx = self._free_idx
        if idx.size == 0:
            raise ValueError("no free space in this maze under the given clearance")
        return tuple(idx[np.argmin(((idx - [r, c]) ** 2).sum(1))])

    # --------------------------------------------------------------- planning
    def cost_to_go(self, goal) -> np.ndarray:
        """Dijkstra from every node within `goal_radius` of `goal`. inf = unreachable.

        Multi-source: the episode ends anywhere inside the goal ball, so seeding
        the whole ball rather than its centre is what makes the field describe the
        actual task.
        """
        key = (round(float(goal[0]), 4), round(float(goal[1]), 4))
        if key in self._cache:
            return self._cache[key]

        n = self.cfg.resolution
        dist = np.full((n, n), np.inf)
        target = (np.hypot(self.X - float(goal[0]), self.Y - float(goal[1]))
                  <= self.cfg.goal_radius) & self.free
        if not target.any():  # goal sealed off; fall back to its nearest free node
            gr, gc = self._nearest_free(*self.to_cell(goal))
            target = np.zeros_like(self.free)
            target[gr, gc] = True

        heap = []
        for r, c in np.argwhere(target):
            dist[r, c] = 0.0
            heap.append((0.0, int(r), int(c)))
        heapq.heapify(heap)

        step_x = self.xs[1] - self.xs[0]
        node_cost, free = self.node_cost, self.free
        while heap:
            d, r, c = heapq.heappop(heap)
            if d > dist[r, c]:
                continue
            for dr, dc, w in _NEIGHBOURS:
                rr, cc = r + dr, c + dc
                if not (0 <= rr < n and 0 <= cc < n) or not free[rr, cc]:
                    continue
                # Trapezoidal: charge the mean of the two endpoint multipliers, so
                # the cost of an edge does not depend on which end it is expanded from.
                nd = d + w * step_x * 0.5 * (node_cost[r, c] + node_cost[rr, cc])
                if nd < dist[rr, cc]:
                    dist[rr, cc] = nd
                    heapq.heappush(heap, (nd, rr, cc))

        self._cache[key] = dist
        return dist

    def waypoints(self, start, goal, max_steps: int = 20000) -> np.ndarray | None:
        """Steepest descent on the cost-to-go field. None if unreachable."""
        field = self.cost_to_go(goal)
        r, c = self._nearest_free(*self.to_cell(start))
        if not np.isfinite(field[r, c]):
            return None
        n = self.cfg.resolution
        out = [np.asarray(start, float)]
        for _ in range(max_steps):
            if field[r, c] == 0.0:
                break
            best, br, bc = field[r, c], r, c
            for dr, dc, _w in _NEIGHBOURS:
                rr, cc = r + dr, c + dc
                if 0 <= rr < n and 0 <= cc < n and field[rr, cc] < best:
                    best, br, bc = field[rr, cc], rr, cc
            if (br, bc) == (r, c):
                break
            r, c = br, bc
            out.append(self.to_xy(r, c))
        return np.asarray(out)

    def reachable(self, start, goal) -> bool:
        f = self.cost_to_go(goal)
        r, c = self._nearest_free(*self.to_cell(start))
        return bool(np.isfinite(f[r, c]))


@dataclass
class ControllerConfig:
    """Pure-pursuit + velocity PD.

    PointMaze's action is a force on a damped double integrator (probed: a unit
    action adds ~0.238 to the velocity per step, `action[0]` on x and `action[1]`
    on y), so tracking a geometric path needs a velocity controller rather than a
    position one. Commanding a position directly makes the ball overshoot corners
    and bounce, which is precisely the wall contact this planner exists to avoid.
    """

    lookahead: float = 0.7
    """How far along the path to aim, in world units. Roughly half a cell: large
    enough to smooth the grid staircase, small enough not to cut corners."""
    speed: float = 10.0
    """Commanded cruise speed. Tuned over a grid at 20 episodes x 3 maps: this is
    the knee. Below it the demonstrations are needlessly long (speed 3.5 costs
    138 steps on UMaze against 52 here); above it length barely improves while
    wall contact rises, because the action saturates at the +-1 clip and the
    controller degrades toward bang-bang -- speed 14 buys 3 steps on UMaze and
    triples hugging on Large (3.9% -> 9.0%)."""
    kv: float = 2.0
    """Velocity-error gain."""
    slow_radius: float = 0.7
    """Inside this distance of the final waypoint the commanded speed tapers to
    zero, so the ball settles inside the goal ball instead of oscillating."""


class PlannerPolicy:
    """A demonstrator with the same call signature as a trained policy.

    `act(obs)` takes the FLAT observation the training stack produces and returns
    a 2-vector action. That makes it a drop-in for a trained policy, so its
    success rate and clearance are measured on exactly the same yardstick as
    every trained policy in this project.

    OBSERVATION LAYOUT -- a trap worth stating explicitly. `adapt_observations`
    uses gymnasium's `flatten`, which walks a Dict space in SORTED KEY ORDER, not
    in the order the env happens to list them. For PointMaze that is
    `achieved_goal, desired_goal, observation`, giving 8 dimensions:

        obs[0:2]  achieved_goal   -- the agent's (x, y)
        obs[2:4]  desired_goal    -- the goal's (x, y)
        obs[4:6]  observation[:2] -- (x, y) again, duplicated
        obs[6:8]  observation[2:] -- (vx, vy)

    Assuming the intuitive `[x, y, vx, vy, gx, gy]` instead makes obs[4:6] read
    as the goal when it is really the position, so the controller believes it has
    already arrived and commands nothing. That failure is silent -- the episode
    simply times out -- which is why the indices are named here rather than
    inlined as magic numbers.
    """

    POS = slice(0, 2)
    GOAL = slice(2, 4)
    VEL = slice(6, 8)

    def __init__(self, planner: MazePlanner, cfg: ControllerConfig | None = None):
        self.planner = planner
        self.cfg = cfg or ControllerConfig()
        self._path: np.ndarray | None = None
        self._goal: np.ndarray | None = None
        self._i = 0

    def reset(self) -> None:
        self._path, self._goal, self._i = None, None, 0

    def _ensure_path(self, pos: np.ndarray, goal: np.ndarray) -> None:
        # Replan when the goal changes, and when the ball has drifted far from the
        # path it was following (a wall graze can push it off).
        if self._goal is None or not np.allclose(goal, self._goal, atol=1e-6):
            self._goal = np.asarray(goal, float).copy()
            self._path = self.planner.waypoints(pos, self._goal)
            self._i = 0
            return
        if self._path is not None and len(self._path):
            if np.min(np.linalg.norm(self._path - pos, axis=1)) > 1.0:
                self._path = self.planner.waypoints(pos, self._goal)
                self._i = 0

    def act(self, obs, deterministic: bool = True) -> np.ndarray:
        obs = np.asarray(obs, float).reshape(-1)
        pos, goal, vel = obs[self.POS], obs[self.GOAL], obs[self.VEL]
        self._ensure_path(pos, goal)
        if self._path is None or len(self._path) == 0:
            return np.zeros(2, dtype=np.float32)

        # Advance the tracking index to the closest point at or after the current
        # one, so the controller never aims backwards along the path.
        d = np.linalg.norm(self._path[self._i:] - pos, axis=1)
        self._i += int(np.argmin(d))

        # Pure pursuit: walk forward until the lookahead distance is exceeded.
        j = self._i
        while j + 1 < len(self._path) and np.linalg.norm(self._path[j] - pos) < self.cfg.lookahead:
            j += 1
        target = self._path[j]

        to_target = target - pos
        norm = float(np.linalg.norm(to_target))
        if norm < 1e-8:
            direction = np.zeros(2)
        else:
            direction = to_target / norm

        remaining = float(np.linalg.norm(self._path[-1] - pos))
        speed = self.cfg.speed * min(1.0, remaining / max(self.cfg.slow_radius, 1e-9))
        desired_vel = direction * speed
        action = self.cfg.kv * (desired_vel - vel)
        return np.clip(action, -1.0, 1.0).astype(np.float32)
