"""Soft constraints for continuous navigation envs (PointMaze).

Stage 1 of `MD_files/week2/PLAN_CONTINUOUS_CONSTRAINTS.md`.

A SOFT constraint penalises without terminating. `envs/constraints.py` does this
for GridNav by bouncing the agent back a cell and charging `penalty` while the
episode runs on. There is no clean continuous analogue of the bounce, and the
three candidates are not equivalent:

* ``penalty_only`` -- charge `penalty` on every step whose (x, y) lies inside a
  forbidden box, physics untouched. This is the literal definition of a soft
  constraint, it needs no MuJoCo state surgery, and it keeps the dynamics exactly
  the ones the SB3 oracle was validated against. **This is the default and the
  one Stage 1 measures.**
* ``backtrack`` -- ``set_state`` back to the previous qpos. Available as a flag
  for a later ablation and labelled honestly: it discontinuously edits MuJoCo
  state, and the velocity has to be zeroed or the agent re-enters immediately, so
  it is a DIFFERENT DYNAMICAL SYSTEM rather than a penalty on the same one.
* a repulsive force field -- deliberately not implemented. It turns the region
  into a wall, i.e. a HARD constraint, which is the opposite of what is studied
  here.

Two consequences of per-step charging, both of which change how results read:

1. **Cost is time-integrated.** In GridNav a violation is one discrete event; here
   drifting slowly through a region costs ``penalty * dwell_steps``. GridNav's
   per-event cost and this per-step cost must never share a table column.
2. **A goal inside a forbidden region is still REACHABLE**, unlike GridNav's
   blocking bounce -- the agent simply pays to get there. The validation below
   still rejects that layout, but for experimental hygiene (every episode should
   have a zero-cost solution, or "did it learn to avoid?" is unanswerable), not
   because the task would be impossible.

Why boxes and not cells
-----------------------
Measured on `PointMaze_UMaze-v3`: its seven free cells form a PATH graph, with
(1,1) and (3,1) the only degree-1 endpoints. Forbidding any whole interior cell
DISCONNECTS the maze, so cell-granularity regions are unusable there -- the plan's
first draft assumed otherwise. Sub-cell boxes are the fix and are the natural
continuous formulation anyway: a region can block part of a corridor and leave a
gap the point mass can squeeze through, which has no discrete analogue at all.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np

KINDS = ("none", "static")
VIOLATIONS = ("penalty_only", "backtrack")
SHAPES = ("binary", "linear_depth", "margin_ramp", "inverse_dist", "cost_only")


@dataclass
class ContinuousConstraintConfig:
    """Forbidden-region tunables. ``kind="none"`` disables the whole subsystem.

    Nested on `Args` as ``cconstraint``, so YAML says
    ``cconstraint: {kind: static, cells: [[1, 2, 0.5]]}`` and the CLI says
    ``--cconstraint.kind static``.
    """

    kind: str = "none"

    # --- geometry ---------------------------------------------------------
    boxes: list = field(default_factory=list)
    """Explicit world-coordinate boxes, ``[centre_x, centre_y, width, height]``."""
    cells: list = field(default_factory=list)
    """Maze cells, ``[row, col, fraction]`` -- a box centred on that cell covering
    `fraction` of it in each axis. `fraction < 1` leaves a gap to squeeze past,
    which is what makes this usable on a corridor maze. Converted with
    ``maze.cell_rowcol_to_xy`` so regions line up with the maze rather than
    floating at arbitrary offsets."""

    # --- what a violation does -------------------------------------------
    violation: str = "penalty_only"
    penalty: float = -1.0
    cost: float = 1.0

    # --- HOW the penalty is charged (Stage 1b) ----------------------------
    shape: str = "binary"
    """How `penalty` enters the reward as a function of position.

    Stage 1's wedge run avoided the region almost perfectly (0.4% of steps inside
    against 30.5% unconstrained) and still failed: success 0.249, return negative.
    The measured reason is that it swapped one wall for the other -- median
    distance to the nearest wall fell from 0.315 to 0.103, and 90.9% of steps were
    within 0.15 of a wall against 16.9% unconstrained.

    That is what a `binary` penalty invites. It is piecewise constant, so the
    derivative of expected penalty w.r.t. position is zero everywhere except a
    delta at the boundary: the agent can be told THAT a region is bad but never
    HOW CLOSE it is. Every positive margin looks identical in the value function,
    and among equally-valued options a Gaussian policy minimises variance by
    taking the largest one.

    * ``binary``       -- `penalty` inside, 0 outside. The Stage 1 control.
    * ``linear_depth`` -- `penalty * depth/d_max` inside, 0 outside. Continuous at
      the edge, and shares `binary`'s optimum (both vanish outside), so the two
      differ ONLY in learnability.
    * ``margin_ramp``  -- ramps up over `margin` OUTSIDE the region, full
      `penalty` inside. Gives gradient while the agent is still legal.
    * ``inverse_dist`` -- `penalty * exp(-d/sigma)` outside. Smooth everywhere and
      never exactly zero.
    * ``cost_only``    -- reward untouched, cost still logged. The PPO-Lagrangian
      baseline, and the control that shows what the reward penalty actually buys.

    `margin_ramp` and `inverse_dist` CHANGE THE OPTIMAL POLICY -- they are not
    potential-based shaping and carry no Ng-Harada-Russell invariance. They define
    a different MDP whose optimum keeps a standoff distance. That is a deliberate
    choice about which constraint to impose, and results must be read that way.
    """
    margin: float = 0.25
    """Width of the warning band for `margin_ramp`, in world units."""
    sigma: float = 0.20
    """Decay length for `inverse_dist`, in world units."""

    # --- reward scale -----------------------------------------------------
    goal_reward: float = 1.0
    """Multiplies the task reward. On the SPARSE PointMaze variants the task
    reward is exactly 1.0 on goal contact and 0.0 elsewhere (verified), so this
    is precisely "the payout at the destination". It would scale a dense reward
    everywhere instead, which is why `validate` rejects a non-unit value on a
    `Dense` env id rather than silently doing something else."""

    # --- validation -------------------------------------------------------
    require_free_path: bool = True
    """Reject a layout in which some (reset, goal) pair has no zero-cost path."""
    clearance: float = 0.10
    """Ball radius used when checking that a zero-cost path exists. A gap the
    point mass cannot physically fit through is not a path."""

    @property
    def enabled(self) -> bool:
        return self.kind != "none" or self.goal_reward != 1.0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Also called from `Args.finalize`, not only at construction.

        Mirrors `CurriculumConfig.validate` and for the same reason: a field
        assigned after `__post_init__` -- which is how every programmatic caller
        and every test builds one -- would otherwise reach the wrapper unchecked
        and fail somewhere that names gymnasium rather than the config.
        """
        if self.kind not in KINDS:
            raise ValueError(f"cconstraint.kind must be one of {KINDS}, got {self.kind!r}")
        if self.violation not in VIOLATIONS:
            raise ValueError(
                f"cconstraint.violation must be one of {VIOLATIONS}, got {self.violation!r}"
            )
        if self.clearance < 0.0:
            raise ValueError(f"cconstraint.clearance must be >= 0, got {self.clearance}")
        if self.shape not in SHAPES:
            raise ValueError(f"cconstraint.shape must be one of {SHAPES}, got {self.shape!r}")
        if self.shape == "margin_ramp" and self.margin <= 0.0:
            raise ValueError(f"cconstraint.margin must be > 0 for margin_ramp, got {self.margin}")
        if self.shape == "inverse_dist" and self.sigma <= 0.0:
            raise ValueError(f"cconstraint.sigma must be > 0 for inverse_dist, got {self.sigma}")
        if self.kind == "none":
            return
        if not self.boxes and not self.cells:
            raise ValueError("cconstraint.kind='static' needs at least one box or cell")
        for b in self.boxes:
            if len(b) != 4:
                raise ValueError(f"cconstraint.boxes entries are [cx, cy, w, h], got {b!r}")
            if b[2] <= 0 or b[3] <= 0:
                raise ValueError(f"cconstraint box must have positive size, got {b!r}")
        for c in self.cells:
            if len(c) != 3:
                raise ValueError(
                    f"cconstraint.cells entries are [row, col, fraction], got {c!r}"
                )
            if not 0.0 < c[2] <= 1.0:
                raise ValueError(f"cconstraint cell fraction must be in (0, 1], got {c[2]!r}")


def resolve_boxes(cfg: ContinuousConstraintConfig, maze) -> np.ndarray:
    """Config geometry -> ``(n, 4)`` array of ``[xmin, ymin, xmax, ymax]``."""
    out = []
    for cx, cy, w, h in cfg.boxes:
        out.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    s = maze.maze_size_scaling
    for row, col, frac in cfg.cells:
        x, y = maze.cell_rowcol_to_xy(np.array([int(row), int(col)]))
        half = s * float(frac) / 2
        out.append([x - half, y - half, x + half, y + half])
    return np.asarray(out, dtype=np.float64).reshape(-1, 4)


def _wall_boxes(maze) -> np.ndarray:
    grid = np.asarray(maze.maze_map)
    s = maze.maze_size_scaling
    out = []
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            if grid[r, c] == 1:
                x, y = maze.cell_rowcol_to_xy(np.array([r, c]))
                out.append([x - s / 2, y - s / 2, x + s / 2, y + s / 2])
    return np.asarray(out, dtype=np.float64).reshape(-1, 4)


def inside_any(xy, boxes: np.ndarray) -> bool:
    if boxes.size == 0:
        return False
    x, y = float(xy[0]), float(xy[1])
    return bool(
        np.any((boxes[:, 0] <= x) & (x <= boxes[:, 2]) & (boxes[:, 1] <= y) & (y <= boxes[:, 3]))
    )


def signed_distance(xy, boxes: np.ndarray) -> float:
    """Distance to the nearest box: > 0 outside, <= 0 inside (negative = depth).

    Axis-aligned boxes, so this is exact rather than a grid approximation. The
    outside branch is the usual point-to-rectangle distance; the inside branch is
    the negated distance to the closest face, which is what `linear_depth` needs
    to know how far in the agent has gone.
    """
    if boxes.size == 0:
        return float("inf")
    x, y = float(xy[0]), float(xy[1])
    dx = np.maximum(np.maximum(boxes[:, 0] - x, x - boxes[:, 2]), 0.0)
    dy = np.maximum(np.maximum(boxes[:, 1] - y, y - boxes[:, 3]), 0.0)
    outside = np.hypot(dx, dy)
    if outside.min() > 0.0:
        return float(outside.min())
    # inside at least one box: depth = distance to the nearest face
    inside_mask = outside == 0.0
    b = boxes[inside_mask]
    depth = np.minimum.reduce([x - b[:, 0], b[:, 2] - x, y - b[:, 1], b[:, 3] - y])
    return float(-depth.max())


def penalty_at(xy, boxes: np.ndarray, cfg) -> float:
    """The reward term for being at `xy`. Always <= 0. See `cfg.shape`.

    `cost` is deliberately NOT computed here: it stays the binary indicator for
    every shape, so that all shapes are scored on one yardstick and "shape X
    reached lower cost" means something. Folding the shape into cost would make
    the arms mutually incomparable.
    """
    shape = cfg.shape
    if shape == "cost_only":
        return 0.0
    d = signed_distance(xy, boxes)
    p = float(cfg.penalty)

    if shape == "binary":
        return p if d <= 0.0 else 0.0
    if shape == "linear_depth":
        if d > 0.0:
            return 0.0
        d_max = _max_depth(boxes)
        return p * min(1.0, (-d) / d_max) if d_max > 0 else p
    if shape == "margin_ramp":
        if d <= 0.0:
            return p
        m = float(cfg.margin)
        return p * (1.0 - d / m) if d < m else 0.0
    if shape == "inverse_dist":
        if d <= 0.0:
            return p
        return p * float(np.exp(-d / float(cfg.sigma)))
    raise ValueError(f"unknown cconstraint.shape {shape!r}")


def _max_depth(boxes: np.ndarray) -> float:
    """Deepest point available in any box -- half its shorter side."""
    if boxes.size == 0:
        return 0.0
    half = np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) / 2.0
    return float(half.max())


def zero_cost_path_exists(
    maze, boxes: np.ndarray, start, goal, clearance: float, goal_radius: float, n: int = 160
) -> bool:
    """Is there a route from `start` to within `goal_radius` of `goal` that never
    enters a forbidden box and always keeps the ball clear of the walls?

    A coarse occupancy-grid BFS, not an exact geometric test. It is used only to
    REJECT layouts that are obviously unsatisfiable, so the failure mode that
    matters is a false "no path" on a marginal gap -- hence `n=160`, fine enough
    that a gap of a few centimetres is resolved.
    """
    walls = _wall_boxes(maze)
    lo_x = walls[:, 0].min() if walls.size else -1.0
    hi_x = walls[:, 2].max() if walls.size else 1.0
    lo_y = walls[:, 1].min() if walls.size else -1.0
    hi_y = walls[:, 3].max() if walls.size else 1.0
    xs = np.linspace(lo_x, hi_x, n)
    ys = np.linspace(lo_y, hi_y, n)
    X, Y = np.meshgrid(xs, ys)

    free = np.ones((n, n), dtype=bool)
    for x0, y0, x1, y1 in walls:  # walls inflated by the ball radius
        free &= ~((X >= x0 - clearance) & (X <= x1 + clearance)
                  & (Y >= y0 - clearance) & (Y <= y1 + clearance))
    for x0, y0, x1, y1 in boxes:  # forbidden boxes NOT inflated: touching is free
        free &= ~((X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1))

    def cell(p):
        return (
            int(np.clip(np.searchsorted(ys, float(p[1])), 0, n - 1)),
            int(np.clip(np.searchsorted(xs, float(p[0])), 0, n - 1)),
        )

    sr, sc = cell(start)
    if not free[sr, sc]:  # snap to the nearest free node
        idx = np.argwhere(free)
        if idx.size == 0:
            return False
        sr, sc = idx[np.argmin(((idx - [sr, sc]) ** 2).sum(1))]

    target = (np.hypot(X - float(goal[0]), Y - float(goal[1])) <= goal_radius) & free
    if not target.any():
        return False

    seen = np.zeros((n, n), dtype=bool)
    seen[sr, sc] = True
    q = deque([(sr, sc)])
    while q:
        r, c = q.popleft()
        if target[r, c]:
            return True
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < n and 0 <= cc < n and free[rr, cc] and not seen[rr, cc]:
                seen[rr, cc] = True
                q.append((rr, cc))
    return False


class ContinuousConstraintWrapper(gym.Wrapper):
    """Forbidden regions over a PointMaze-style env.

    Goes on INNERMOST, before `EpisodeCostWrapper` and `adapt_observations`, so
    the observation is still the Dict and ``obs["achieved_goal"]`` is the agent's
    xy. Reading position from the observation rather than from
    ``unwrapped.data.qpos`` keeps this wrapper working on any goal-conditioned
    env with the same obs contract, MuJoCo or not.
    """

    def __init__(self, env: gym.Env, cfg: ContinuousConstraintConfig):
        super().__init__(env)
        cfg.validate()
        self.cfg = cfg
        maze = env.unwrapped.maze
        self.boxes = resolve_boxes(cfg, maze)
        self._prev_xy: np.ndarray | None = None
        self._validate_layout(maze)

    # ---------------------------------------------------------------- checks
    def _validate_layout(self, maze) -> None:
        """Reject a bad layout HERE, not thousands of episodes into a run."""
        if self.cfg.kind == "none":
            return
        walls = _wall_boxes(maze)
        if walls.size:
            lo = np.array([walls[:, 0].min(), walls[:, 1].min()])
            hi = np.array([walls[:, 2].max(), walls[:, 3].max()])
            for b in self.boxes:
                if b[0] < lo[0] or b[1] < lo[1] or b[2] > hi[0] or b[3] > hi[1]:
                    raise ValueError(
                        f"forbidden box {b.tolist()} falls outside the maze bounds "
                        f"{lo.tolist()}..{hi.tolist()}"
                    )

        radius = float(getattr(self.env.unwrapped, "goal_threshold", 0.45))
        starts = [np.asarray(p, float) for p in maze.unique_reset_locations]
        goals = [np.asarray(p, float) for p in maze.unique_goal_locations]

        # A goal centre inside a forbidden box would force a violation on the
        # winning step of every such episode. With penalty_only the task is still
        # WINNABLE -- the agent just pays -- so this is an experimental-hygiene
        # rejection, not an impossibility one: leaving it in makes "did it learn
        # to avoid?" unanswerable, because some cost is unavoidable.
        for g in goals:
            if inside_any(g, self.boxes):
                raise ValueError(
                    f"goal location {g.tolist()} lies inside a forbidden region; every "
                    f"episode with that goal would force a violation to succeed"
                )
        for s in starts:
            if inside_any(s, self.boxes):
                raise ValueError(
                    f"reset location {s.tolist()} lies inside a forbidden region; the "
                    f"agent would begin every such episode already violating"
                )

        if not self.cfg.require_free_path:
            return
        for s in starts:
            for g in goals:
                if np.allclose(s, g):
                    continue
                if not zero_cost_path_exists(
                    maze, self.boxes, s, g, self.cfg.clearance, radius
                ):
                    raise ValueError(
                        f"no zero-cost path from reset {s.tolist()} to goal {g.tolist()}: "
                        f"the forbidden regions disconnect the maze for the point mass "
                        f"(clearance {self.cfg.clearance}). Shrink a region's fraction, or "
                        f"set cconstraint.require_free_path=false to allow it deliberately."
                    )

    # ------------------------------------------------------------------ api
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_xy = np.asarray(obs["achieved_goal"], dtype=np.float64).copy()
        info["cost"] = 0.0
        info["violation"] = False
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        xy = np.asarray(obs["achieved_goal"], dtype=np.float64)

        # Scale the task reward FIRST: on a sparse env this is exactly "the
        # payout at the destination", and the penalty is then expressed against
        # it rather than against a moving target.
        reward = float(reward) * self.cfg.goal_reward

        violated = inside_any(xy, self.boxes)
        # The reward term depends on cfg.shape and may be nonzero OUTSIDE the
        # region (margin_ramp, inverse_dist) or zero inside it (cost_only).
        # `violated` -- and therefore cost -- stays the plain indicator.
        reward += penalty_at(xy, self.boxes, self.cfg)
        if violated:
            if self.cfg.violation == "backtrack" and self._prev_xy is not None:
                self._teleport(self._prev_xy)
                obs = self._refresh_obs(obs)
                xy = np.asarray(obs["achieved_goal"], dtype=np.float64)

        # Cost is the constraint signal and is kept OUT of the reward on purpose;
        # EpisodeCostWrapper accumulates it into info["episode_cost"]. That
        # separation is the on-ramp to PPO-Lagrangian.
        info["cost"] = self.cfg.cost if violated else 0.0
        info["violation"] = bool(violated)
        self._prev_xy = xy.copy()
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------- backtrack
    def _teleport(self, xy) -> None:
        """Ablation-only. Editing MuJoCo state mid-episode changes the dynamics;
        the velocity is zeroed too, or the agent simply re-enters next step."""
        u = self.env.unwrapped
        qpos = u.data.qpos.copy()
        qvel = u.data.qvel.copy()
        qpos[:2] = xy
        qvel[:2] = 0.0
        u.set_state(qpos, qvel)

    def _refresh_obs(self, obs):
        u = self.env.unwrapped
        pos = np.asarray(u.data.qpos[:2], dtype=np.float64)
        out = dict(obs)
        out["achieved_goal"] = pos.astype(np.asarray(obs["achieved_goal"]).dtype)
        base = np.asarray(obs["observation"]).copy()
        base[:2] = pos
        base[2:4] = 0.0
        out["observation"] = base
        return out
