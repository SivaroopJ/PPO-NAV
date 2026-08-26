"""Wall-ranging observation for PointMaze — the Track B channel.

WHY THIS EXISTS
---------------
The Track A observation is 8 floats of rank 6: `[pos, goal, pos (again), velocity]`. It
contains **no obstacle information whatsoever** — walls are MuJoCo box geoms the policy
never sees. That is a design choice shared with the field (OGBench uses the same low-dim
state on the same D4RL layouts), and it caps generalisation absolutely: a BC policy trained
on one map scores 0.095 on another, *below* the 0.106 random baseline, because the only way
it can represent "there is a wall here" is by memorising a position.

This module gives the policy local geometry: `n_rays` distances to the nearest wall,
appended to the existing observation.

THREE DESIGN COMMITMENTS
------------------------

**1. Appended to `obs["observation"]`, never as a new Dict key.** gymnasium flattens a Dict
space in SORTED KEY ORDER, so a key named `lidar` would sort between `achieved_goal` and
`desired_goal` and shift everything after it — silently invalidating every 8-dim checkpoint
and the POS/GOAL/VEL slices that `envs/planner.py` reads. Extending `observation` keeps the
prefix byte-identical:

    obs[0:2] pos | obs[2:4] goal | obs[4:6] pos | obs[6:8] vel | obs[8:8+N] rays

This is the arrangement `envs/continuous_constraints.py` already uses for its `sdf` channel,
and it has a large payoff: **`PlannerPolicy` works unchanged under Track B**, because it
reads only `obs[0:2]`, `obs[2:4]` and `obs[6:8]`. Track B needs no new demonstrator.

**2. Local, and scale-free.** Distances are clipped to `max_range` and divided by it, so a
feature means the same thing on a map of any size and no map identity enters the
observation. There is no map id and no global occupancy — only what is nearby, which is the
only thing that can transfer.

**3. Exact against the real collision model, not an approximation of it.** The agent is a
MuJoCo *sphere* of radius 0.1 and the walls are axis-aligned boxes, so the region its centre
cannot enter is the Minkowski sum of a disc and an AABB: a rectangle inflated by `r` on each
axis **with quarter-disc corners**. Inflating the AABB by `r` and casting against that is the
obvious shortcut and it is wrong by up to `r(sqrt(2)-1)` ~= 0.041 world units at the corners
— an observation that disagrees with the collision model exactly where collisions happen.
`cast_rays` therefore intersects the inflated slabs **and** the four corner circles and takes
the nearer hit. Closed-form, vectorised over boxes, no scipy.

A NOTE ON THE RAY FRAME
-----------------------
The point mass is two slide joints and a sphere: it has NO heading, so there is no body
frame to work in. Two options, both shipped:

* `world` — fixed bearings. Simple, and every maze in the bank shares a global orientation.
* `goal`  — ray 0 points at the goal. Task-relative, so the same wall in the same place
  relative to where the agent is trying to go produces the same features regardless of which
  compass direction that happens to be. Strictly more transferable in principle; costs the
  policy the ability to learn "north is usually open".

`world` is the default because it is the weaker assumption. Which one is better is an
empirical question and an ablation, not something to decide here.
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

#: Slices of the FLAT observation. Duplicated from envs/planner.py deliberately -- see the
#: module docstring there for why assuming `[x, y, vx, vy, gx, gy]` is a silent failure.
POS = slice(0, 2)
GOAL = slice(2, 4)


@dataclass
class LidarConfig:
    """Every field lands in `config.yaml` and in the checkpoint, so a run says exactly
    what its policy could see."""

    enabled: bool = False
    """OFF means the wrapper is never constructed -- this repo's convention for
    `cconstraint`, `count_bonus` and `curriculum` alike. Every Track A run is therefore
    byte-identical to before this module existed."""

    n_rays: int = 16
    """Rays, evenly spaced over the full circle. 16 gives 22.5 degrees between rays; at
    `max_range` 2.0 that is a 0.78-unit gap at the far end, so a one-cell (1.0) opening is
    still resolved at maximum range."""

    frame: str = "world"
    """`world` = fixed bearings; `goal` = ray 0 points at the goal. See the module
    docstring; this is an ablation, not a settled question."""

    max_range: float = 2.0
    """World units. Two cells: local enough that the feature cannot encode the map, far
    enough to see the far side of a corridor and the mouth of a junction."""

    agent_radius: float = 0.1
    """The MuJoCo sphere radius from assets/point/point.xml. Rays are cast against walls
    inflated by this, so a reading of 0 means "the centre cannot advance", which is the
    same event the physics calls a contact."""

    no_hit: float = 1.0
    """Normalised value reported when nothing is within `max_range`, i.e. "clear"."""

    def validate(self) -> None:
        if self.n_rays < 1:
            raise ValueError(f"lidar.n_rays must be >= 1, got {self.n_rays}")
        if self.frame not in ("world", "goal"):
            raise ValueError(f"lidar.frame must be 'world' or 'goal', got {self.frame!r}")
        if self.max_range <= 0:
            raise ValueError(f"lidar.max_range must be > 0, got {self.max_range}")
        if self.agent_radius < 0:
            raise ValueError(f"lidar.agent_radius must be >= 0, got {self.agent_radius}")

    @property
    def n_obs(self) -> int:
        return self.n_rays if self.enabled else 0


def ray_angles(cfg: LidarConfig, xy, goal) -> np.ndarray:
    """Bearings for each ray, in world radians."""
    base = np.arange(cfg.n_rays, dtype=np.float64) * (2.0 * np.pi / cfg.n_rays)
    if cfg.frame == "goal":
        d = np.asarray(goal, float) - np.asarray(xy, float)
        # Degenerate only when the agent is exactly on the goal, where the episode has
        # already terminated; fall back to the world frame rather than emitting NaN.
        if np.hypot(d[0], d[1]) > 1e-9:
            base = base + np.arctan2(d[1], d[0])
    return base


def cast_rays(xy, boxes: np.ndarray, cfg: LidarConfig, goal=None) -> np.ndarray:
    """Distance to the first wall along each ray, normalised to [0, 1].

    Exact for a disc of radius `agent_radius` against axis-aligned boxes: the swept
    obstacle is each box inflated by `r` on both axes with quarter-disc corners, so a ray
    is tested against the inflated rectangle AND the four corner circles, and the nearest
    hit wins. Testing the inflated rectangle alone over-reports the obstacle at the corners
    by up to `r(sqrt(2)-1)`.

    Returns `(n_rays,)` float32 in [0, 1]; `cfg.no_hit` where nothing is in range.
    """
    p = np.asarray(xy, dtype=np.float64).reshape(2)
    ang = ray_angles(cfg, p, goal if goal is not None else p)
    dirs = np.stack([np.cos(ang), np.sin(ang)], axis=1)          # (R, 2)
    R = cfg.n_rays
    best = np.full(R, np.inf)

    if boxes.size:
        b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        r = float(cfg.agent_radius)

        # --- ray vs the two CROSS-SHAPED slabs ---
        # The Minkowski sum of a disc of radius r and an AABB is NOT the AABB inflated by
        # r on both axes -- that fully-inflated box includes the four corner SQUARES,
        # which lie strictly outside the true region. It is the union of
        #   [x0-r, x1+r] x [y0, y1]   (inflated on x only)
        #   [x0, x1] x [y0-r, y1+r]   (inflated on y only)
        #   four quarter-discs of radius r at the corners
        # Casting against the fully-inflated box instead is a trap that LOOKS like a
        # conservative approximation and is not: at a corner it reports the obstacle
        # r*(sqrt(2)-1) ~= 0.041 units NEARER than it is, and because it is nearer it wins
        # the min() against the corner circles, so adding the circles does not rescue it.
        # Pinned by tests/test_lidar.py::test_the_corner_is_a_quarter_disc_not_an_inflated_rectangle.
        pad = np.array([[r, 0.0], [0.0, r]])                     # (2, 2) x-slab, y-slab
        t_box = np.full((R, b.shape[0]), np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / dirs                                     # (R, 2)
            for k in range(2):
                lo = b[:, :2] - pad[k]
                hi = b[:, 2:] + pad[k]
                t1 = (lo[None, :, :] - p[None, None, :]) * inv[:, None, :]   # (R, B, 2)
                t2 = (hi[None, :, :] - p[None, None, :]) * inv[:, None, :]
                tmin = np.nanmax(np.minimum(t1, t2), axis=2)     # (R, B)
                tmax = np.nanmin(np.maximum(t1, t2), axis=2)
                hit = (tmax >= np.maximum(tmin, 0.0)) & (tmax >= 0.0)
                t_box = np.minimum(t_box, np.where(hit, np.maximum(tmin, 0.0), np.inf))

        # --- ray vs the four corner circles ---
        # Testing the full circles rather than quarter arcs is safe: the part of each
        # circle outside its own corner quadrant lies inside one of the two slabs above,
        # so it can never produce a hit nearer than the true surface.
        cx = np.stack([b[:, 0], b[:, 2], b[:, 0], b[:, 2]], axis=1)   # (B, 4)
        cy = np.stack([b[:, 1], b[:, 1], b[:, 3], b[:, 3]], axis=1)
        c = np.stack([cx.ravel(), cy.ravel()], axis=1)                # (4B, 2)
        f = p[None, :] - c                                            # (4B, 2)
        # |f + t*d|^2 = r^2 ; a == 1 because d is a unit vector.
        bq = 2.0 * (dirs @ f.T)                                       # (R, 4B)
        cq = (f * f).sum(axis=1) - r * r                              # (4B,)
        disc = bq * bq - 4.0 * cq[None, :]
        ok = disc >= 0.0
        sq = np.sqrt(np.where(ok, disc, 0.0))
        t_a = 0.5 * (-bq - sq)
        t_b = 0.5 * (-bq + sq)
        # Nearest non-negative root. A negative near root with a positive far root means
        # the origin is inside the circle -> distance 0, which is the honest reading when
        # the ball is already in contact.
        t_c = np.where(t_a >= 0.0, t_a, np.where(t_b >= 0.0, 0.0, np.inf))
        t_c = np.where(ok, t_c, np.inf)

        best = np.minimum(t_box.min(axis=1), t_c.min(axis=1))

    d = np.clip(best, 0.0, cfg.max_range) / cfg.max_range
    return np.where(np.isfinite(best), d, cfg.no_hit).astype(np.float32)


class LidarObservationWrapper(gym.Wrapper):
    """Append `n_rays` wall distances to `obs["observation"]`.

    Sits INSIDE `adapt_observations` (it edits the Dict) and outside
    `ContinuousConstraintWrapper`, so the two channels compose: constraint features land
    after the rays and both keep the 8-float prefix intact.

    Wall geometry is read once at construction from `env.unwrapped.maze` — the walls are
    static for the lifetime of an env, and re-deriving them per step would dominate the
    step cost.
    """

    def __init__(self, env: gym.Env, cfg: LidarConfig):
        super().__init__(env)
        cfg.validate()
        self.cfg = cfg
        from envs.continuous_constraints import _wall_boxes

        # Must go through `_wall_boxes`, which compares on str(): a maze_map mixing ints
        # with "r"/"g" markers becomes a STRING array under a plain np.asarray and this
        # would silently see ZERO walls -- i.e. report "clear" everywhere, which is the
        # single worst failure this module could have.
        self.walls = _wall_boxes(env.unwrapped.maze)
        if self.walls.size == 0:
            raise ValueError(
                "lidar found no walls in this maze; refusing to emit an all-clear "
                "observation that would look like a valid one"
            )

        inner = self.observation_space["observation"]
        k = cfg.n_rays
        lo = np.concatenate([inner.low, np.zeros(k, inner.dtype)])
        hi = np.concatenate([inner.high, np.ones(k, inner.dtype)])
        spaces = dict(self.observation_space.spaces)
        spaces["observation"] = gym.spaces.Box(lo, hi, dtype=inner.dtype)
        self.observation_space = gym.spaces.Dict(spaces)

    def _extend(self, obs):
        # `achieved_goal` is the agent's xy and `desired_goal` the target's -- read from
        # the observation rather than from unwrapped.data.qpos so this works on any
        # goal-conditioned env with the same Dict contract, MuJoCo or not.
        xy = np.asarray(obs["achieved_goal"], dtype=np.float64)[:2]
        goal = np.asarray(obs["desired_goal"], dtype=np.float64)[:2]
        rays = cast_rays(xy, self.walls, self.cfg, goal=goal)
        out = dict(obs)
        out["observation"] = np.concatenate(
            [np.asarray(obs["observation"]), rays]
        ).astype(self.observation_space["observation"].dtype)
        return out

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        return self._extend(obs), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return self._extend(obs), r, term, trunc, info
