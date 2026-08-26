"""Reward mechanisms for the Sibling Rivalry comparison, and the geodesic distance.

WHERE THE REWARD LIVES, AND WHY IT IS NOT AN ENV WRAPPER
--------------------------------------------------------
Every arm's reward is computed HERE, post hoc, from a completed episode's recorded
world-frame `(pos, goal)` trace. The env's own reward is discarded. Three reasons:

1. Two of the arms cannot be expressed in a wrapper at all. Sibling Rivalry's reward
   depends on the SIBLING's terminal state, and no single env can know its sibling.
   Splitting the arms across "wrapper" and "trainer" mechanisms would mean they differ
   by more than the arithmetic, which is exactly the confound PPO_SR.md section 7 forbids.
2. It keeps the LOGGED metric comparable. Because the env still emits its own raw sparse
   {0, 1} signal, `episodes.csv::episodic_return` and `is_success` mean the same thing on
   every arm, and the four learning curves can be overlaid even though the four training
   rewards cannot. Shaped returns go to `sr.csv` instead. This is the same separation
   CLAUDE.md demands for cost ("do not fold cost into the reward").
3. `envs/` stays untouched, as does `ppo/`.

WHICH DISTANCE EACH MODE USES
-----------------------------
Euclidean, except for the geodesic shaping term of `geodesic_progress`. In particular
SR uses EUCLIDEAN distance, as the paper does (Trott et al. footnote 1: "a straightforward
metric, such as L1 or L2 distance, is often sufficient"). That is not an aesthetic choice:
the SR reward needs `d(s_T, gbar)` where `gbar` is the sibling's terminal state, which is
an ARBITRARY point, not a goal cell -- a geodesic field seeded there would have to be
recomputed per pair and the cache would be unbounded (see `GeodesicDistance`).

The delta success test is Euclidean in every mode, because the environment's own
termination test is Euclidean (`maze_v4.py`: `norm <= 0.45`). If the reward's success set
disagreed with the env's, `is_success` in the logs would mean something different from
the +1 in the return, which is the worst kind of silent inconsistency.

NO SUCCESS BONUS ON THE DENSE ARMS -- AND WHY THAT IS STILL A CORRECT OBJECTIVE
------------------------------------------------------------------------------
`euclid_dense` and `geodesic_progress` are PPO_SR.md sections 4 and 5 taken literally:
`-d` and `d(prev) - d(cur)`, with no `+1` term. That does not make success suboptimal:

  * `euclid_dense` pays a NEGATIVE amount every step, so reaching the goal -- which
    terminates the episode -- truncates the sum and strictly raises the return.
  * `geodesic_progress` telescopes to `d_geo(s_0) - d_geo(s_T)` exactly (gamma = 1), which
    is maximised at `d_geo(s_T) = 0`, and `d_geo` is identically zero on the success set
    by construction (the field is multi-source-seeded over the whole delta-ball).

A consequence worth stating, because it is the honest reading of the geodesic arm: at
gamma = 1 the telescoping makes `geodesic_progress` the SAME OBJECTIVE as a terminal
`-d_geo(s_T)` reward. The two differ only in credit-assignment variance, not in what they
optimise. So the geodesic arm is not merely "denser" than the terminal arms -- it is the
terminal geodesic objective with a lower-variance estimator.
"""

from __future__ import annotations

import numpy as np

from envs.planner import MazePlanner, PlannerConfig

REWARD_MODES = ("sparse", "euclid_dense", "geodesic_progress", "euclid_terminal", "sr")

#: Modes whose reward is paid only on the final transition. These require
#: `bootstrap_on_truncation = False` and are the paper's own formulation.
TERMINAL_MODES = ("sparse", "euclid_terminal", "sr")


# --------------------------------------------------------------------------- distances
def euclid(xy, target) -> float:
    """L2 distance between one point and one target."""
    return float(np.linalg.norm(np.asarray(xy, float) - np.asarray(target, float)))


def euclid_batch(xy: np.ndarray, target) -> np.ndarray:
    """(B, 2) -> (B,)."""
    return np.linalg.norm(np.asarray(xy, float) - np.asarray(target, float), axis=-1)


class GeodesicDistance:
    """Shortest collision-free path length to a goal, over one fixed maze geometry.

    HOW IT IS COMPUTED
    ------------------
    Multi-source Dijkstra on an 8-connected regular grid over the maze's bounding box,
    via `envs.planner.MazePlanner.cost_to_go`, which already exists for the behavioural-
    cloning demonstrator. Nodes closer to a wall than `ball_radius` are removed from the
    free set, so the result is the geodesic available to the POINT MASS, not to an
    idealised zero-radius point -- a gap the ball cannot enter is not a path.

    Three `PlannerConfig` settings are load-bearing and are NOT the planner's defaults:

      clearance_weight = 0.0   The demonstrator charges extra for hugging walls, which
                               makes its "distance" a clearance-preferring cost rather
                               than a shortest path. Zero collapses the per-node
                               multiplier to 1.0 and recovers a true geodesic.
      ball_radius      = 0.10  KEPT non-zero, deliberately (see above).
      goal_radius      = delta The field is seeded from every free node within delta of
                               the goal, so d_geo == 0 on exactly the environment's own
                               success set and the shaping term agrees with termination.

    CACHING -- AND THE TWO BUGS IT HAS TO AVOID AT ONCE
    ---------------------------------------------------
    `MazePlanner.cost_to_go` caches on the goal rounded to 4 decimal places. PointMaze
    jitters the goal by +-0.25 EVERY episode, so that cache never hits: it would run one
    Dijkstra per episode (0.08-0.25 s, against a 250-step episode) and grow without bound
    at 200*200*8 = 320 kB per entry.

    The obvious fix -- key on the goal CELL, which the jitter provably cannot leave, and
    seed the field at the cell CENTRE -- is bounded and fast, and it is WRONG. It was
    tried, and it cost the geodesic baseline most of its success rate on the easy and
    medium mazes:

        The field's zero set is then the delta-ball around the CELL CENTRE, while the
        environment's success set is the delta-ball around the JITTERED GOAL, and those
        are displaced by up to 0.33. Measured on a trained easy-maze policy: of 13 failed
        episodes, 5 ended with d_geo == 0 EXACTLY -- the reward was calling them a perfect
        finish while the environment scored them a failure.

    The error analysis that motivated cell-centre seeding was about the per-step PROGRESS
    signal, where a spatially constant offset cancels in `d(prev) - d(cur)`; it measured
    3-4% and looked harmless. The zero SET is the part that does not cancel, and at the
    end of an episode it is the only part that matters.

    So the key is a fine grid instead: the goal is rounded to `quantise` (default 0.05)
    world units, the field is seeded at that rounded point, and the seed therefore sits
    within `quantise/2` = 0.025 of the true goal -- an order of magnitude inside the 0.45
    success radius. The cache stays bounded because the jitter is bounded: +-0.25 on each
    axis at 0.05 resolution is at most 11*11 = 121 distinct fields per goal cell (39 MB at
    resolution 200), built lazily. `max_fields` caps it for the case of a map with many
    goal cells, where the product would not be small.

    Remaining approximations, both bounded and both unavoidable here:
      * grid discretisation, ~3 cm at resolution 200 over a ~10-unit map;
      * 8-connected Dijkstra overestimates a true Euclidean geodesic by the standard
        octile anisotropy, up to ~8% on a pure diagonal.

    COST
    ----
    One Dijkstra per goal cell at construction (0.08 s at resolution 120, 0.21 s at 200),
    then O(1) per lookup. `MazePlanner.to_cell` costs 32 us because of its two
    `searchsorted` calls; the grid is uniform, so `batch` below indexes arithmetically
    instead and measures 0.8 us -- a 38x speedup. Call it once per episode on the whole
    (T+1, 2) position array, never per step.
    """

    def __init__(self, maze, *, delta: float = 0.45, resolution: int = 200,
                 ball_radius: float = 0.10, precompute: bool = True,
                 quantise: float = 0.05, max_fields: int = 256) -> None:
        cfg = PlannerConfig(
            resolution=resolution,
            ball_radius=ball_radius,
            clearance_weight=0.0,   # -> a true shortest path, not the BC demonstrator's cost
            goal_radius=delta,      # -> d_geo == 0 on exactly the env's success set
        )
        self.maze = maze
        self.planner = MazePlanner(maze, boxes=None, cfg=cfg)
        self.quantise = float(quantise)
        self.max_fields = int(max_fields)
        self._fields: dict[tuple[int, int], np.ndarray] = {}

        # Uniform grid -> arithmetic indexing. Cached as scalars so `batch` touches no
        # attribute lookups on the planner in its inner loop.
        xs, ys = self.planner.xs, self.planner.ys
        self._x0, self._dx = float(xs[0]), float(xs[1] - xs[0])
        self._y0, self._dy = float(ys[0]), float(ys[1] - ys[0])
        self._n = int(resolution)

        if precompute:
            # A warm start only: one field per goal cell centre, so the first episodes do
            # not all pay for a Dijkstra. The jittered goals fill in around it lazily.
            for cell_xy in maze.unique_goal_locations:
                self._field_for(np.asarray(cell_xy, float))

    # -------------------------------------------------------------------- internals
    def _key(self, goal_xy) -> tuple[int, int]:
        """The goal snapped to the `quantise` grid. Bounded because the jitter is."""
        g = np.asarray(goal_xy, float)
        return (int(round(g[0] / self.quantise)), int(round(g[1] / self.quantise)))

    def _field_for(self, goal_xy) -> np.ndarray:
        key = self._key(goal_xy)
        field = self._fields.get(key)
        if field is None:
            # Seed at the SNAPPED GOAL, never at the cell centre -- see the class
            # docstring for what cell-centre seeding cost.
            seed = np.array(key, float) * self.quantise
            field = self.planner.cost_to_go(seed)
            if len(self._fields) >= self.max_fields:
                # Only reachable on a map with many goal cells; with a fixed goal the
                # cache tops out at 121. Evict in insertion order (dicts are ordered).
                self._fields.pop(next(iter(self._fields)))
            self._fields[key] = field
        return field

    # ------------------------------------------------------------------------- api
    def batch(self, xy: np.ndarray, goal_xy) -> np.ndarray:
        """(B, 2) world-frame positions -> (B,) geodesic distances to `goal_xy`."""
        field = self._field_for(goal_xy)
        xy = np.asarray(xy, float).reshape(-1, 2)
        cc = np.clip(((xy[:, 0] - self._x0) / self._dx + 0.5).astype(np.intp), 0, self._n - 1)
        rr = np.clip(((xy[:, 1] - self._y0) / self._dy + 0.5).astype(np.intp), 0, self._n - 1)
        d = field[rr, cc]
        # `inf` means the sample landed inside an inflated wall or in a sealed pocket. A
        # non-finite reward would poison GAE silently, so substitute the largest finite
        # cost-to-go on the map plus the straight-line residual: strictly worse than any
        # reachable state, still ordered, and still finite.
        if not np.all(np.isfinite(d)):
            finite = field[np.isfinite(field)]
            ceiling = float(finite.max()) if finite.size else 0.0
            bad = ~np.isfinite(d)
            d = d.copy()
            d[bad] = ceiling + euclid_batch(xy[bad], goal_xy)
        return d

    def __call__(self, xy, goal_xy) -> float:
        return float(self.batch(np.asarray(xy, float)[None, :], goal_xy)[0])

    @property
    def n_fields(self) -> int:
        """How many Dijkstra fields are cached. Bounded by the number of goal cells."""
        return len(self._fields)


# ----------------------------------------------------------------------------- rewards
def episode_reward(
    mode: str,
    pos: np.ndarray,
    goal: np.ndarray,
    *,
    anti_goal: np.ndarray | None = None,
    geodesic: GeodesicDistance | None = None,
    delta: float = 0.45,
) -> np.ndarray:
    """Rewards for one COMPLETED episode. Returns (T,) float64.

    `pos` is (T+1, 2) raw world-frame states s_0 .. s_T; `r[t]` is the payout for the
    transition s_t --a_t--> s_{t+1}, so `r[-1]` is the terminal payout.

    The five modes, and nothing else, are the difference between the arms:

        sparse             r[T-1] = 1 if d(s_T, g) <= delta else 0
        euclid_dense       r[t]   = -||s_{t+1} - g||                        every t
        geodesic_progress  r[t]   = d_geo(s_t, g) - d_geo(s_{t+1}, g)       every t
        euclid_terminal    r[T-1] = 1 if d <= delta else -d(s_T, g)         (paper Eq. 2)
        sr                 r[T-1] = 1 if d <= delta else
                                    min(0, -d(s_T, g) + d(s_T, gbar))       (paper Eq. 3)

    `anti_goal` is required by, and only meaningful for, `sr`; `geodesic` likewise for
    `geodesic_progress`. Both raise rather than defaulting, because a silently-zero
    anti-goal would turn SR into naive shaping and look like a mediocre result rather
    than a bug.
    """
    if mode not in REWARD_MODES:
        raise ValueError(f"unknown reward_mode {mode!r}; expected one of {REWARD_MODES}")
    pos = np.asarray(pos, float).reshape(-1, 2)
    goal = np.asarray(goal, float).reshape(2)
    n = pos.shape[0] - 1
    if n < 1:
        raise ValueError(f"episode needs at least one transition; got pos of shape {pos.shape}")

    r = np.zeros(n, dtype=np.float64)
    d_terminal = euclid(pos[-1], goal)
    reached = d_terminal <= delta

    if mode == "sparse":
        r[-1] = 1.0 if reached else 0.0

    elif mode == "euclid_dense":
        r[:] = -euclid_batch(pos[1:], goal)

    elif mode == "geodesic_progress":
        if geodesic is None:
            raise ValueError("reward_mode 'geodesic_progress' requires a GeodesicDistance")
        d = geodesic.batch(pos, goal)          # (T+1,), one lookup for the whole episode
        r[:] = d[:-1] - d[1:]

    elif mode == "euclid_terminal":
        r[-1] = 1.0 if reached else -d_terminal

    elif mode == "sr":
        if anti_goal is None:
            raise ValueError(
                "reward_mode 'sr' requires an anti_goal (the sibling's terminal state). "
                "Passing None would silently reduce SR to naive distance shaping."
            )
        if reached:
            r[-1] = 1.0
        else:
            # Paper Eq. 3, and byte-for-byte the reference implementation's
            # `clamp(drg - dra, -inf, 0)` in salesforce/sibling-rivalry
            # base/learners/distance.py, where drg = -d(s, g) and dra = -d(s, gbar).
            r[-1] = min(0.0, -d_terminal + euclid(pos[-1], anti_goal))

    return r
