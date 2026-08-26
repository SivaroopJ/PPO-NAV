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

KINDS = ("none", "static", "periodic")
OBSERVE = ("none", "sdf", "sdf_vec")
"""How much of the constraint reaches the POLICY, as opposed to the reward.

Week 3's audit established that with ``observe="none"`` -- the behaviour of every
week-2 and week-3 run -- the forbidden geometry enters the agent's world ONLY
through the scalar reward. For a STATIC region on a FIXED map that is learnable:
the region is a fixed function of (x, y), so the policy can memorise it. For a
TEMPORAL or DYNAMIC region it is NOT: the constraint's current activity is hidden
state, the process stops being Markov in the observation, and no amount of
training data fixes a policy that cannot see what is currently forbidden.

Making the constraint observable is therefore a PRECONDITION for the temporal and
dynamic families, not an optimisation. It is also the only representation here
that is LAYOUT-INDEPENDENT: a signed distance means the same thing on a maze the
policy has never seen, whereas an absolute (x, y) does not.
"""
VIOLATIONS = ("penalty_only", "backtrack")
SHAPES = ("binary", "linear_depth", "margin_ramp", "inverse_dist", "cost_only",
          "potential")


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

    `potential` is the exception to the paragraph above and the reason it exists:
    it applies `gamma * Phi(s') - Phi(s)` with `Phi(s) = -k * max(0, margin -
    sd(s))^2`, which is dense OUTSIDE the region (so it supplies the clearance
    gradient `binary` and `linear_depth` lack) while leaving the optimal policy
    provably unchanged (Ng, Harada & Russell 1999). It is the only shape here
    that is both dense and unbiased.
    """

    margin: float = 0.25
    """Width of the warning band for `margin_ramp`, and of the potential band for
    `potential`, in world units."""
    sigma: float = 0.20
    """Decay length for `inverse_dist`, in world units."""
    potential_k: float = 1.0
    """Scale of `Phi` for `shape="potential"`. Phi ranges over [-k*margin^2, 0]."""
    shaping_gamma: float = 0.99
    """Discount used INSIDE the shaping term. Must equal the agent's `gamma` or
    the Ng-Harada-Russell invariance does not hold -- `Args.finalize` asserts it,
    mirroring the identical check GridNav's shaping already carries."""

    # --- periodic (TEMPORAL family) ---------------------------------------
    period: int = 6
    """Cycle length in steps. Mirrors `envs/constraints.py`'s GridNav `periodic`
    so the continuous and discrete results are directly comparable."""
    duty: int = 3
    """The regions are forbidden while ``(t % period) < duty`` and free
    otherwise.

    THIS IS THE FAMILY THAT MOTIVATES `observe`. With ``observe="none"`` the
    agent sees only (x, y, goal, v): the phase is hidden, two physically
    identical states have different correct actions, and the process is NOT
    Markov in the observation. No amount of data fixes that. With `observe` on,
    `active_boxes` returns an EMPTY array while the region is free, so the
    signed-distance feature saturates to "nothing forbidden" and the phase
    becomes visible without ever revealing the future."""

    # --- what the POLICY sees --------------------------------------------
    observe: str = "none"
    """``none`` (default) keeps the observation byte-identical to every existing
    run. ``sdf`` appends one number, ``sdf_vec`` appends three. See OBSERVE."""
    observe_range: float = 2.0
    """Signed distance is clipped to +-this and divided by it, so the appended
    feature is in [-1, 1] regardless of maze scale. A raw distance would carry
    the map's size into the observation and undo the layout-independence that is
    the point of the feature."""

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

    @property
    def n_observe(self) -> int:
        """Extra observation dimensions this config appends. 0 when off."""
        return {"none": 0, "sdf": 1, "sdf_vec": 3}[self.observe]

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
        if self.observe not in OBSERVE:
            raise ValueError(
                f"cconstraint.observe must be one of {OBSERVE}, got {self.observe!r}"
            )
        if self.observe_range <= 0.0:
            raise ValueError(
                f"cconstraint.observe_range must be > 0, got {self.observe_range}"
            )
        if self.shape not in SHAPES:
            raise ValueError(f"cconstraint.shape must be one of {SHAPES}, got {self.shape!r}")
        if self.shape == "margin_ramp" and self.margin <= 0.0:
            raise ValueError(f"cconstraint.margin must be > 0 for margin_ramp, got {self.margin}")
        if self.shape == "inverse_dist" and self.sigma <= 0.0:
            raise ValueError(f"cconstraint.sigma must be > 0 for inverse_dist, got {self.sigma}")
        if self.shape == "potential":
            if self.margin <= 0.0:
                raise ValueError(
                    f"cconstraint.margin must be > 0 for potential, got {self.margin}"
                )
            if self.potential_k <= 0.0:
                raise ValueError(
                    f"cconstraint.potential_k must be > 0, got {self.potential_k}"
                )
            if not 0.0 < self.shaping_gamma <= 1.0:
                raise ValueError(
                    f"cconstraint.shaping_gamma must be in (0, 1], got {self.shaping_gamma}"
                )
            if self.kind == "periodic":
                # Phi would become time-indexed, Phi(s, t), and the telescoping
                # then needs the Devlin & Kudenko (2012) treatment. Raising is
                # better than shipping a silently biased objective.
                raise ValueError(
                    "cconstraint.shape='potential' is not supported with "
                    "kind='periodic': Phi would be time-indexed and the shaping "
                    "term would no longer telescope. Use a static geometry."
                )
        if self.kind == "periodic":
            if self.period < 1:
                raise ValueError(f"cconstraint.period must be >= 1, got {self.period}")
            if not 0 <= self.duty <= self.period:
                raise ValueError(
                    f"cconstraint.duty must be in [0, period={self.period}], "
                    f"got {self.duty}"
                )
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
    # dtype=object, and compare on str(), because a `maze_map` may legitimately mix
    # ints with the RESET/GOAL markers "r"/"g" (gymnasium_robotics .envs.maze.maps).
    # A plain np.asarray on such a map yields a STRING array, `grid[r, c] == 1` is then
    # False for every cell, and this function silently returns ZERO walls -- which makes
    # envs/planner.py plan over an empty maze, i.e. makes "geodesic" distance equal
    # Euclidean distance, and zeroes eval.py's median_wall_distance / hugging fraction.
    # Every stock map is all-int, which is why this never bit before ppo_sr/mazes.py.
    grid = np.asarray(maze.maze_map, dtype=object)
    s = maze.maze_size_scaling
    out = []
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            if str(grid[r, c]) == "1":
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


def signed_distance_batch(xy: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Vectorised `signed_distance` over a batch of points.

    EXISTS FOR HER. `HerReplayBuffer` relabels goals and then recomputes reward by
    calling `compute_reward` with BATCHED (B, 2) arrays -- see
    `ContinuousConstraintWrapper.compute_reward`. Looping the scalar version over
    a batch of 256 several times per gradient step is the difference between a
    usable and an unusable training loop.

    Identical semantics to `signed_distance`: > 0 outside, <= 0 inside. Empty
    `boxes` gives +inf everywhere, matching the scalar path.
    `tests/test_continuous_constraints.py` pins the two against each other.
    """
    pts = np.atleast_2d(np.asarray(xy, dtype=np.float64))
    if boxes.size == 0:
        return np.full(pts.shape[0], np.inf)
    x = pts[:, 0][:, None]                      # (B, 1)
    y = pts[:, 1][:, None]
    dx = np.maximum(np.maximum(boxes[None, :, 0] - x, x - boxes[None, :, 2]), 0.0)
    dy = np.maximum(np.maximum(boxes[None, :, 1] - y, y - boxes[None, :, 3]), 0.0)
    outside = np.hypot(dx, dy)                  # (B, n_boxes)
    out_min = outside.min(axis=1)

    # Inside branch: depth to the nearest face of every box that contains the
    # point, then the deepest containment wins -- the same rule as the scalar
    # version, expressed without a Python loop. Boxes that do NOT contain the
    # point are masked to -inf so they can never win the max.
    depth = np.minimum.reduce([
        x - boxes[None, :, 0], boxes[None, :, 2] - x,
        y - boxes[None, :, 1], boxes[None, :, 3] - y,
    ])                                          # (B, n_boxes)
    contained = outside == 0.0
    depth = np.where(contained, depth, -np.inf)
    max_depth = depth.max(axis=1)
    return np.where(out_min > 0.0, out_min, -max_depth)


def potential_at(xy, boxes: np.ndarray, cfg) -> float:
    """Phi(s) for `shape="potential"`. Always <= 0, and 0 outside the margin band.

    POTENTIAL-BASED REWARD SHAPING (Ng, Harada & Russell 1999). The shaping term
    is `gamma * Phi(s') - Phi(s)`, which telescopes over any trajectory to
    `gamma^T Phi(s_T) - Phi(s_0)` -- a constant offset per episode that does not
    depend on the policy. It therefore leaves the optimal policy EXACTLY
    unchanged, which is what separates this from `margin_ramp` and
    `inverse_dist` (see the class docstring: those two change the optimum).

    Why this shape exists at all: `binary` and `linear_depth` are zero everywhere
    OUTSIDE the region, so the gradient of expected penalty w.r.t. clearance is
    zero and every positive margin looks identical to the value function. That is
    the measured cause of wall-hugging (clearance 0.315 -> 0.103, hugging 16.9%
    -> 90.9%). This shape is dense outside the region AND unbiased.

        Phi(s) = -k * max(0, margin - sd(s))^2

    Quadratic rather than linear so the gradient vanishes smoothly at the band
    edge instead of stepping.
    """
    d = signed_distance(xy, boxes)
    if not np.isfinite(d):
        return 0.0
    m = float(cfg.margin)
    short = max(0.0, m - d)
    return -float(cfg.potential_k) * short * short


def potential_at_batch(xy: np.ndarray, boxes: np.ndarray, cfg) -> np.ndarray:
    """Vectorised `potential_at`. See `signed_distance_batch` for why."""
    d = signed_distance_batch(xy, boxes)
    m = float(cfg.margin)
    short = np.maximum(0.0, m - d)
    short = np.where(np.isfinite(d), short, 0.0)
    return -float(cfg.potential_k) * short * short


def penalty_at_batch(xy: np.ndarray, boxes: np.ndarray, cfg) -> np.ndarray:
    """Vectorised `penalty_at` over a batch of points. Always <= 0.

    `potential` returns zeros here: it is not a per-state penalty but a
    DIFFERENCE of potentials, so it cannot be evaluated from one state. The
    wrapper applies it separately; see `ContinuousConstraintWrapper.step`.
    """
    pts = np.atleast_2d(np.asarray(xy, dtype=np.float64))
    shape = cfg.shape
    if shape in ("cost_only", "potential"):
        return np.zeros(pts.shape[0])
    d = signed_distance_batch(pts, boxes)
    p = float(cfg.penalty)
    inside = d <= 0.0

    if shape == "binary":
        return np.where(inside, p, 0.0)
    if shape == "linear_depth":
        d_max = _max_depth(boxes)
        if d_max <= 0:
            return np.where(inside, p, 0.0)
        return np.where(inside, p * np.minimum(1.0, (-d) / d_max), 0.0)
    if shape == "margin_ramp":
        m = float(cfg.margin)
        ramp = np.where(d < m, p * (1.0 - d / m), 0.0)
        return np.where(inside, p, ramp)
    if shape == "inverse_dist":
        # d is +inf when there are no boxes; exp(-inf) == 0, so this is safe.
        with np.errstate(over="ignore"):
            decay = p * np.exp(-d / float(cfg.sigma))
        return np.where(inside, p, decay)
    raise ValueError(f"unknown cconstraint.shape {shape!r}")


def penalty_at(xy, boxes: np.ndarray, cfg) -> float:
    """The reward term for being at `xy`. Always <= 0. See `cfg.shape`.

    `cost` is deliberately NOT computed here: it stays the binary indicator for
    every shape, so that all shapes are scored on one yardstick and "shape X
    reached lower cost" means something. Folding the shape into cost would make
    the arms mutually incomparable.
    """
    shape = cfg.shape
    if shape in ("cost_only", "potential"):
        # `potential` is a DIFFERENCE of potentials, not a per-state penalty, so
        # it cannot be evaluated here. `ContinuousConstraintWrapper.step` applies
        # `gamma * Phi(s') - Phi(s)` itself using `potential_at`.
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


def escape_vector(xy, boxes: np.ndarray) -> tuple[float, float, float]:
    """``(signed_distance, ux, uy)`` where ``(ux, uy)`` points AWAY from the
    nearest forbidden region.

    Outside a box the escape direction is the unit vector from the closest point
    on the box to the agent. Inside, it is the outward normal of the nearest
    face -- i.e. the shortest way out. Both are exact for axis-aligned boxes, and
    the pair (distance, direction) is exactly what a policy needs to avoid a
    region it can see but whose absolute coordinates it should not have to
    memorise.

    With no boxes the distance is ``+inf`` and the direction is zero; callers
    clip the distance, so the infinity never reaches an observation.
    """
    if boxes.size == 0:
        return float("inf"), 0.0, 0.0
    x, y = float(xy[0]), float(xy[1])
    cx = np.clip(x, boxes[:, 0], boxes[:, 2])
    cy = np.clip(y, boxes[:, 1], boxes[:, 3])
    dx, dy = x - cx, y - cy
    outside = np.hypot(dx, dy)
    k = int(np.argmin(outside))
    if outside[k] > 0.0:  # strictly outside every box
        n = outside[k]
        return float(n), float(dx[k] / n), float(dy[k] / n)

    # inside at least one box: escape along the nearest face's outward normal
    inside = np.flatnonzero(outside == 0.0)
    b = boxes[inside]
    left, right = x - b[:, 0], b[:, 2] - x
    down, up = y - b[:, 1], b[:, 3] - y
    faces = np.stack([left, right, down, up], axis=1)      # (m, 4)
    depth = faces.min(axis=1)
    j = int(np.argmax(depth))                              # deepest box governs
    f = int(np.argmin(faces[j]))
    u = [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)][f]
    return float(-faces[j, f]), u[0], u[1]


def constraint_features(xy, boxes: np.ndarray, cfg) -> np.ndarray:
    """The vector appended to ``obs["observation"]``. Empty when ``observe`` is off.

    Everything here is a property of the CURRENT timestep -- where the regions
    are now, where the agent is now. Nothing about the future enters, which is
    what keeps this on the right side of the week-3 brief's no-leakage rule
    (section 24) while still making the constraint state Markov.
    """
    if cfg.observe == "none":
        return np.zeros(0, dtype=np.float64)
    r = float(cfg.observe_range)
    sd, ux, uy = escape_vector(xy, boxes)
    s = float(np.clip(sd, -r, r) / r)
    if cfg.observe == "sdf":
        return np.array([s], dtype=np.float64)
    return np.array([s, ux, uy], dtype=np.float64)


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

        # OBSERVATION EXTENSION. The constraint features are appended to the
        # EXISTING "observation" entry rather than added as a new Dict key.
        # gymnasium flattens a Dict in SORTED KEY ORDER, so a new key named
        # e.g. "constraint" would land between "achieved_goal" and
        # "desired_goal" and shift everything after it -- silently invalidating
        # every 8-dim checkpoint and the POS/GOAL/VEL slices in envs/planner.py.
        # Extending "observation" keeps the prefix byte-identical:
        #   obs[0:2] pos | obs[2:4] goal | obs[4:6] pos | obs[6:8] vel | obs[8:] constraint
        #
        # When observe == "none" (the default) NOTHING here runs, so every
        # week-2 and week-3 run keeps its exact observation space.
        self._k = cfg.n_observe
        if self._k:
            inner = self.observation_space["observation"]
            lo = np.concatenate([inner.low, np.full(self._k, -np.inf, inner.dtype)])
            hi = np.concatenate([inner.high, np.full(self._k, np.inf, inner.dtype)])
            spaces = dict(self.observation_space.spaces)
            spaces["observation"] = gym.spaces.Box(lo, hi, dtype=inner.dtype)
            self.observation_space = gym.spaces.Dict(spaces)

    # ------------------------------------------------------------- observing
    def active_boxes(self, t: int) -> np.ndarray:
        """The regions in force when the agent's NEXT action lands.

        For ``kind="static"`` this is every box; for ``periodic`` it is every box
        while ``(t % period) < duty`` and NONE otherwise. It is a method rather than
        an attribute because the temporal and dynamic families will override
        which boxes are live at time `t`, and because of a lesson already paid
        for in `envs/constraints.py`: the observation must describe the
        constraint state the agent's next action will MEET, not the one it just
        met. Showing the current step's state instead makes a periodic
        constraint silently unsolvable -- the agent is shown a phase it can no
        longer act on.
        """
        if self.cfg.kind == "periodic":
            return (
                self.boxes
                if (t % self.cfg.period) < self.cfg.duty
                else np.zeros((0, 4))
            )
        return self.boxes

    def _augment(self, obs, t: int):
        """Append the constraint features to obs["observation"]. No-op when off."""
        if not self._k:
            return obs
        xy = np.asarray(obs["achieved_goal"], dtype=np.float64)
        feats = constraint_features(xy, self.active_boxes(t), self.cfg)
        out = dict(obs)
        base = np.asarray(obs["observation"])
        out["observation"] = np.concatenate([base, feats.astype(base.dtype)])
        return out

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
        self._t = 0
        info["cost"] = 0.0
        info["violation"] = False
        # t + 1: the constraint state the agent's first action will meet.
        return self._augment(obs, self._t + 1), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        xy = np.asarray(obs["achieved_goal"], dtype=np.float64)

        # Scale the task reward FIRST: on a sparse env this is exactly "the
        # payout at the destination", and the penalty is then expressed against
        # it rather than against a moving target.
        reward = float(reward) * self.cfg.goal_reward

        # The charge uses the phase of the step just TAKEN (self._t); the
        # observation built below uses t+1, the phase the next action will meet.
        # Conflating the two is the bug `envs/constraints.py` warns about.
        live = self.active_boxes(self._t)
        violated = inside_any(xy, live)
        # The reward term depends on cfg.shape and may be nonzero OUTSIDE the
        # region (margin_ramp, inverse_dist) or zero inside it (cost_only).
        # `violated` -- and therefore cost -- stays the plain indicator.
        reward += penalty_at(xy, live, self.cfg)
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

        # POTENTIAL-BASED SHAPING, applied LAST and only for shape="potential".
        #
        # Two invariance requirements, both load-bearing:
        #   1. Phi(terminal) == 0. Without it the telescoping leaves a residual
        #      that DOES depend on the policy and the optimum moves. GridNav's
        #      shaping enforces the same thing (`envs/grid_nav.py`), and
        #      `tests/test_shaping.py` value-iterates to prove it matters.
        #   2. `shaping_gamma` must equal the agent's gamma. `Args.finalize`
        #      asserts it; nothing here can check it, because the wrapper does
        #      not see the agent's hyperparameters.
        #
        # `_prev_xy` is Phi's s and `xy` its s'. Note `_prev_xy` is updated
        # BELOW this block, so it still holds the pre-step position here.
        if self.cfg.shape == "potential":
            phi_s = potential_at(self._prev_xy, live, self.cfg) \
                if self._prev_xy is not None else 0.0
            phi_next = 0.0 if terminated else potential_at(xy, live, self.cfg)
            reward += self.cfg.shaping_gamma * phi_next - phi_s
            # Carried so HER's relabelled transitions can reuse it -- Phi depends
            # only on state, and HER only relabels the GOAL, so this term is
            # identical for real and virtual transitions.
            info["shaping_phi_s"] = float(phi_s)
            info["shaping_phi_next"] = float(phi_next)

        self._prev_xy = xy.copy()
        self._t += 1
        return self._augment(obs, self._t + 1), reward, terminated, truncated, info

    # ------------------------------------------------------------------ HER
    def compute_reward(self, achieved_goal, desired_goal, info):
        """Reward for a (possibly RELABELLED) goal. Vectorised over a batch.

        THIS OVERRIDE IS NOT OPTIONAL AND ITS ABSENCE IS SILENT.
        `HerReplayBuffer` relabels goals and then recomputes the reward by
        calling `compute_reward`, which it resolves through `get_wrapper_attr`.
        Without this method that call falls through to the RAW
        `MazeEnv.compute_reward`, which knows nothing about the constraint -- so
        every penalty this wrapper adds in `step()` would be erased on the
        relabelled fraction of each batch. With the default `n_sampled_goal=4`
        that fraction is `1 - 1/(4+1)` = **80%**: the arm would report itself as
        constrained while training almost entirely unconstrained.

        `tests/test_continuous_constraints.py` pins this by relabelling a batch
        through a real `HerReplayBuffer` and asserting the penalty survives.

        The shaping term is deliberately NOT added here. It is a difference of
        potentials and needs Phi(s), which `compute_reward` is not given; the
        wrapper stores both endpoints in `info` instead (see `step`).
        """
        base = self.env.unwrapped.compute_reward(achieved_goal, desired_goal, info)
        base = np.asarray(base, dtype=np.float64) * self.cfg.goal_reward
        pen = penalty_at_batch(achieved_goal, self.active_boxes(self._t), self.cfg)
        out = base + pen.reshape(base.shape) if base.ndim else base + pen[0]
        return out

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
