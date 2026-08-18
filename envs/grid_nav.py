"""GridNav — a configurable grid navigation environment.

v0 (what PLAN.md specifies, and all that is needed to start):
    size x size grid, an agent and a goal at random positions.
    action_space      = Discrete(4)                       up/down/left/right
    observation_space = Box(0, 1, (2*size*size,))         two one-hot planes, flattened
    reward            = +1.0 on reaching the goal, -0.01 per step
    terminates        on reaching the goal
    truncates         at max_steps = 4*size

Everything for the later difficulty ramp (reward tiles, walls, hazards, moving
goals, size scaling) is already wired as config flags and extra observation
planes, so adding difficulty is a YAML change and not a code change.

Design notes worth knowing before you edit this file
----------------------------------------------------
* Row 0 is the TOP row. `MOVES[0]` is (-1, 0) = up = toward row 0. Every
  "my agent moves the wrong way" bug traces back to disagreeing with this.
* Moving into a wall or off the edge is a NO-OP, not a slide along the edge.
  A slide would let the agent make lateral progress from an invalid action,
  which quietly changes the exploration problem.
* Truncation is handled INSIDE this env rather than by a `TimeLimit` wrapper,
  because `max_steps` must be `4 * size` and `size` is a runtime kwarg -- a
  single `gym.register(max_episode_steps=...)` cannot express that.
* All randomness goes through `self.np_random` (seeded by `reset(seed=...)`),
  never the global `np.random`. This is what makes runs reproducible.
* The observation ENCODING is a config flag too. `obs_window: w` replaces the
  full-grid planes with a w x w egocentric crop, so the observation is `C*w*w`
  wide and no longer depends on `size`. It defaults to off (None = the full
  grid), and with it off the transition stream is byte-identical to v0's.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from envs.constraints import ConstraintConfig, ConstraintEngine, PositionHistory

# Row-major, row 0 at the top. Keep this table and the docstring in sync.
ACTION_NAMES = ("up", "down", "left", "right")
MOVES = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.int64)

SHAPING_POTENTIALS = ("manhattan", "bfs", "bfs_dynamic")


@dataclass
class GridNavConfig:
    """All tunables. v0 uses only the first block; the rest default to off.

    The later-difficulty fields exist now so that `_build_planes` and the config
    schema never need a breaking change mid-project.
    """

    # --- v0 ---------------------------------------------------------------
    size: int = 5
    max_steps: int | None = None  # None -> 4 * size
    random_start: bool = True
    random_goal: bool = True
    step_penalty: float = -0.01
    goal_reward: float = 1.0

    # --- sparse-reward escape hatch (Ng et al. 1999 potential shaping) -----
    # Phi(s) = -distance(agent, goal). Policy-invariant ONLY if
    # shaping_gamma == the agent's gamma AND Phi(terminal) == 0. Both are
    # enforced (the latter here, the former by an assert in ppo/config.py).
    shaping: bool = False
    shaping_gamma: float = 0.99
    shaping_potential: str = "manhattan"
    """Which distance Phi(s) = -d(agent, goal) measures. `manhattan` is the
    original and stays the default so `configs/gridnav_shaped.yaml` keeps its
    meaning byte for byte.

    * `manhattan`   -- ignores walls and forbidden regions. On a constrained
                       config that points the agent straight AT a region.
    * `bfs`         -- shortest path over `walls | permanent_blockers()`. A
                       plan-based potential (Grzes & Kudenko 2008); the blocker
                       set is constant within an episode, so this is one BFS
                       per reset in the common case.
    * `bfs_dynamic` -- shortest path over `walls | active_mask()`, i.e. a
                       TIME-INDEXED Phi(s, t). `trigger_lockout` and `periodic`
                       change their passable set mid-episode, so a time-blind
                       potential gives the wrong gradient half the time.
                       Devlin & Kudenko (2012) extend Ng's invariance result to
                       exactly this: F = gamma*Phi(s',t') - Phi(s,t) is still
                       policy-invariant. tests/test_shaping.py value-iterates
                       both MDPs and pins that for all three settings."""

    # --- difficulty ramp (all off in v0) ----------------------------------
    n_walls: int = 0
    wall_bump_penalty: float = 0.0
    n_hazards: int = 0
    hazard_reward: float = -1.0
    hazard_terminates: bool = True
    n_reward_tiles: int = 0
    reward_tile_value: float = 0.25
    goal_move_every: int = 0  # 0 = static goal; k > 0 = random-walk every k steps
    randomize_layout_each_episode: bool = True

    # --- soft constraints (see envs/constraints.py) -----------------------
    # Nested, so YAML is `env: {constraint: {kind: static}}` and the CLI is
    # `--env.constraint.kind static`. Defaults to kind="none", which disables
    # the subsystem entirely -- no planes, no reward terms, no RNG draws.
    constraint: ConstraintConfig = field(default_factory=ConstraintConfig)

    # --- observation encoding ---------------------------------------------
    obs_window: int | None = None
    """None = the full grid. An odd w >= 3 gives a w x w egocentric crop.

    The full-grid encoding places forbidden regions -- which are RESAMPLED
    EVERY EPISODE -- at absolute coordinates, so the policy has to learn a
    position-dependent map. A crop makes "forbidden cell to my left" one
    pattern that means the same thing everywhere on the grid. Measured on the
    identical static constraint: 0.397 -> 0.994 success, 23x fewer violations
    (RESULTS_CONSTRAINTS.md section 2.05)."""
    obs_oob_plane: bool = True
    """Emit a plane marking in-grid cells. Without it a crop cannot distinguish
    a wall from the edge of the world, which is a different task."""

    # --- misc -------------------------------------------------------------
    cell_px: int = 32  # render scale
    info_verbose: bool = False  # emit agent/goal arrays in info (eval only)

    def __post_init__(self) -> None:
        # `ppo/utils.py::make_env` passes `asdict(args.env)` to gym.make, so the
        # nested dataclass arrives here as a plain dict. Coerce it back.
        if isinstance(self.constraint, dict):
            self.constraint = ConstraintConfig(**self.constraint)
        if self.size < 2:
            raise ValueError(f"size must be >= 2, got {self.size}")
        if self.shaping_potential not in SHAPING_POTENTIALS:
            raise ValueError(
                f"shaping_potential must be one of {SHAPING_POTENTIALS}, "
                f"got {self.shaping_potential!r}"
            )
        if self.obs_window is not None:
            if self.obs_window % 2 == 0:
                raise ValueError(
                    f"obs_window must be odd so the agent sits at the centre, "
                    f"got {self.obs_window}"
                )
            if self.obs_window < 3:
                raise ValueError(f"obs_window must be >= 3, got {self.obs_window}")
            if self.obs_window >= 2 * self.size:
                raise ValueError(
                    f"obs_window {self.obs_window} >= 2*size {2 * self.size}: the crop "
                    f"always contains the whole grid, so it is the full state with "
                    f"padding. Use obs_window: null instead."
                )
        n_cells = self.size * self.size
        n_blocked = self.n_walls + self.n_hazards + self.n_reward_tiles + self.constraint.n_cells
        if n_blocked + 2 > n_cells:
            raise ValueError(
                f"{n_blocked} special tiles + agent + goal do not fit in a "
                f"{self.size}x{self.size} grid ({n_cells} cells)"
            )

    @property
    def resolved_max_steps(self) -> int:
        return self.max_steps if self.max_steps is not None else 4 * self.size


class GridNavEnv(gym.Env):
    """See module docstring. Registered as ``GridNav-v0`` by ``envs/__init__.py``."""

    metadata = {"render_modes": ["rgb_array", "ansi"], "render_fps": 6}

    def __init__(self, render_mode: str | None = None, cfg: GridNavConfig | None = None, **kwargs):
        super().__init__()
        # Accept either a ready-made config or loose kwargs, so both
        # `gym.make("GridNav-v0", size=8)` and `GridNavEnv(cfg=...)` work.
        if cfg is None:
            cfg = GridNavConfig(**kwargs)
        elif kwargs:
            raise TypeError(f"pass either cfg= or loose kwargs, not both (got {sorted(kwargs)})")
        self.cfg = cfg
        self.render_mode = render_mode
        self.max_steps = cfg.resolved_max_steps

        # Plane order is derived from the config and kept on the instance so the
        # observation layout is introspectable (needed by tests, render, and any
        # future CNN that wants to reshape back to (C, H, W)).
        self.plane_names: list[str] = ["agent", "goal"]
        if cfg.n_walls > 0:
            self.plane_names.append("walls")
        if cfg.n_hazards > 0:
            self.plane_names.append("hazards")
        if cfg.n_reward_tiles > 0:
            self.plane_names.append("reward_tiles")
        # Constraint planes come last, so every existing observation layout is
        # unchanged and a v0 checkpoint still describes the same input.
        self.plane_names.extend(cfg.constraint.plane_names())

        # Egocentric crop: the agent plane is dropped (the agent is always the
        # crop centre, so it carries no information and would waste w*w inputs)
        # and replaced by an in-bounds mask, without which "wall" and "off the
        # map" are indistinguishable -- a different task from the intended one.
        self._window = cfg.obs_window
        if self._window is not None:
            self.plane_names = [p for p in self.plane_names if p != "agent"]
            if cfg.obs_oob_plane:
                self.plane_names.insert(0, "in_bounds")
        self._plane_idx = {name: i for i, name in enumerate(self.plane_names)}

        # Instantiated ONLY when enabled -- a disabled engine must draw no random
        # numbers, or the whole np_random stream shifts and RESULTS.md is lost.
        self._constraints = (
            ConstraintEngine(cfg.constraint, cfg.size) if cfg.constraint.enabled else None
        )
        self._pos_history = PositionHistory(cfg.constraint.backtrack_steps)
        self._freeze = 0
        self._n_violations = 0

        n = cfg.size
        # The buffer is always full-grid; the crop is taken from it at the end
        # of _get_obs, so every plane is written the same way whether or not the
        # observation is windowed.
        self._buf = np.zeros((len(self.plane_names), n, n), dtype=np.float32)
        self._obs_side = n if self._window is None else self._window

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(len(self.plane_names) * self._obs_side * self._obs_side,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(len(MOVES))

        # Set in reset(); declared here so attribute errors surface early.
        self._agent = np.zeros(2, dtype=np.int64)
        self._goal = np.zeros(2, dtype=np.int64)
        self._walls = np.zeros((n, n), dtype=bool)
        self._hazards = np.zeros((n, n), dtype=bool)
        self._reward_tiles = np.zeros((n, n), dtype=np.float32)
        self._t = 0
        # BFS distance fields, keyed on (goal cell, blocker mask). Both fully
        # determine the field, so an entry can never go stale; reset() clears it
        # only to bound memory. See _dist_field.
        self._dist_cache: dict[tuple[int, bytes], list[int]] = {}

    # ------------------------------------------------------------------ core

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)  # seeds self.np_random -- must come first
        options = options or {}
        n = self.cfg.size
        self._dist_cache.clear()

        if self.cfg.randomize_layout_each_episode or not self._walls.any():
            self._walls = self._sample_mask(self.cfg.n_walls, forbid=None)
            self._hazards = self._sample_mask(self.cfg.n_hazards, forbid=self._walls)

        blocked = self._walls | self._hazards
        if self._constraints is not None and self.cfg.constraint.freeze_regions:
            # INVERTED PLACEMENT ORDER. Normally the agent and the goal go down
            # first and the regions are sampled around them; with a frozen layout
            # the regions cannot move, so they are placed first and the agent and
            # the goal are sampled around THEM. Without this the frozen regions
            # could land on the goal, which would make the episode unwinnable
            # through no fault of the policy.
            blocked = blocked | self._constraints.frozen_mask(self._walls, self._hazards)
        if "agent" in options:
            self._agent = np.asarray(options["agent"], dtype=np.int64)
        else:
            self._agent = (
                self._sample_free_cell(blocked)
                if self.cfg.random_start
                else np.zeros(2, dtype=np.int64)
            )
        if "goal" in options:
            self._goal = np.asarray(options["goal"], dtype=np.int64)
        else:
            self._goal = (
                self._sample_free_cell(blocked, exclude=self._agent)
                if self.cfg.random_goal
                else np.array([n - 1, n - 1], dtype=np.int64)
            )
        if "walls" in options:
            self._walls = self._mask_from(options["walls"])
        if "hazards" in options:
            self._hazards = self._mask_from(options["hazards"])

        self._reward_tiles = np.zeros((n, n), dtype=np.float32)
        if self.cfg.n_reward_tiles:
            occupied = self._walls | self._hazards
            occupied[tuple(self._agent)] = True
            occupied[tuple(self._goal)] = True
            for cell in self._sample_cells(self.cfg.n_reward_tiles, occupied):
                self._reward_tiles[tuple(cell)] = self.cfg.reward_tile_value

        self._t = 0
        self._freeze = 0
        self._n_violations = 0
        self._pos_history.reset(self._agent)
        self._validate_layout()
        if self._constraints is not None:
            self._reset_constraints()
        return self._get_obs(), self._get_info()

    def _reset_constraints(self) -> None:
        """Place the constraint regions, retrying until the goal is reachable.

        A `static` region is a hard barrier: the agent can never actually pass
        through it, so an unlucky placement can seal the goal off and the config
        silently becomes unsolvable -- which reads as an algorithm failure, not
        an environment bug. Resample instead. The other kinds open up or move
        away, so they are never permanent barriers and never rejected.
        """
        assert self._constraints is not None
        for _ in range(100):
            self._constraints.reset(
                self.np_random, self._walls, self._hazards, self._agent, self._goal
            )
            blocked = self._walls | self._constraints.permanent_blockers()
            if self._goal_reachable(blocked):
                # The first action the agent takes is step 1, so the observation
                # returned by reset() must describe the constraint state at t=1.
                self._constraints.advance_to(1)
                return
        raise RuntimeError(
            "could not place constraint regions leaving the goal reachable after 100 tries; "
            f"n_regions={self.cfg.constraint.n_regions} region_size="
            f"{self.cfg.constraint.region_size} is too dense for a "
            f"{self.cfg.size}x{self.cfg.size} grid with {self.cfg.n_walls} walls"
        )

    def _goal_reachable(self, blocked: np.ndarray) -> bool:
        """Is there any path from the agent to the goal over unblocked cells?"""
        return self._bfs_dist(blocked) is not None

    def _bfs_dist(self, blocked: np.ndarray) -> int | None:
        """Shortest-path length agent -> goal over unblocked cells, or None.

        The generalisation of the old `_goal_reachable`, and the reason it
        exists: `manhattan` ignores walls and forbidden regions, so using it as
        the evaluation oracle (scripts/eval.py) assumes a straight path through
        cells the agent may not enter, and using it as the shaping potential
        (`_potential`) points the agent straight AT a forbidden region. Both
        want the real distance.

        An endpoint standing inside `blocked` reads as unreachable, which is the
        semantics `_reset_constraints` needs from the reachability check.
        `_planning_blockers` clears the agent's own cell, so the potential and
        the oracle never see that case.
        """
        start, goal = tuple(self._agent), tuple(self._goal)
        if blocked[start] or blocked[goal]:
            return None
        d = self._dist_field(blocked)[int(start[0]) * self.cfg.size + int(start[1])]
        return None if d < 0 else int(d)

    def _dist_field(self, blocked: np.ndarray) -> list[int]:
        """BFS distances from the GOAL to every cell; -1 where unreachable.

        Cached on (goal cell, blocker mask), which between them fully determine
        the field -- so a hit can never be stale. Moves are undirected, so a
        single field from the goal answers "how far is the agent" for every
        agent cell, which is what makes this one BFS per episode rather than one
        per step: `walls | permanent_blockers()` does not change within an
        episode, and a `periodic` mask cycles with period <= duty.
        """
        key = (int(self._goal[0]) * self.cfg.size + int(self._goal[1]), blocked.tobytes())
        field = self._dist_cache.get(key)
        if field is None:
            field = self._bfs_field(blocked, key[0])
            self._dist_cache[key] = field
        return field

    def _bfs_field(self, blocked: np.ndarray, source: int) -> list[int]:
        """Flat-index BFS. Plain Python on purpose: measured at 37 us against
        449 us for the numpy-indexed version this replaced, on 8x8. It runs once
        per `_get_info`, i.e. once per environment step, so the constant matters.
        """
        n = self.cfg.size
        wall = blocked.reshape(-1).tolist()
        dist = [-1] * (n * n)
        if wall[source]:
            return dist
        dist[source] = 0
        frontier = [source]
        while frontier:
            nxt = []
            for i in frontier:
                d = dist[i] + 1
                r, c = divmod(i, n)
                if r > 0 and dist[i - n] < 0 and not wall[i - n]:
                    dist[i - n] = d
                    nxt.append(i - n)
                if r < n - 1 and dist[i + n] < 0 and not wall[i + n]:
                    dist[i + n] = d
                    nxt.append(i + n)
                if c > 0 and dist[i - 1] < 0 and not wall[i - 1]:
                    dist[i - 1] = d
                    nxt.append(i - 1)
                if c < n - 1 and dist[i + 1] < 0 and not wall[i + 1]:
                    dist[i + 1] = d
                    nxt.append(i + 1)
            frontier = nxt
        return dist

    def _planning_blockers(self, dynamic: bool = False) -> np.ndarray:
        """Cells a shortest path may not cross.

        `dynamic=False` uses `permanent_blockers()` -- the worst case, i.e. the
        regions that can be shut for the rest of the episode. `dynamic=True`
        uses `active_mask()`, which is what makes Phi time-indexed for the
        `trigger_lockout` and `periodic` families.

        The agent's OWN cell is always passable: it is standing there, so it can
        leave. Without this a `penalty_only` agent sitting inside a region, or a
        `periodic` region switching on underneath it, would read as "goal
        unreachable" and the potential would jump by the whole grid.
        """
        blocked = self._walls
        if self._constraints is not None:
            regions = (
                self._constraints.active_mask()
                if dynamic
                else self._constraints.permanent_blockers()
            )
            if regions.any():
                blocked = blocked | regions  # a fresh array; self._walls is untouched
        pos = tuple(self._agent)
        if blocked[pos]:
            blocked = blocked.copy()
            blocked[pos] = False
        return blocked

    def step(self, action):
        a = int(action)
        if not self.action_space.contains(a):
            raise ValueError(f"invalid action {action!r}, expected 0..{len(MOVES) - 1}")

        phi_s = self._potential() if self.cfg.shaping else 0.0

        # The step counter moves first so the constraint engine can be advanced
        # to the step actually being executed before anything consults it.
        # Nothing between here and the old increment site reads `self._t`, so
        # this is a no-op when constraints are disabled.
        self._t += 1
        if self._constraints is not None:
            self._constraints.advance_to(self._t)

        proposed = self._agent + MOVES[a]
        if self._freeze > 0:
            # Stunned by an earlier violation: the action is discarded, but the
            # step still counts against max_steps. That time cost is the point.
            self._freeze -= 1
            bump = 0.0
        elif self._is_blocked(proposed):
            bump = self.cfg.wall_bump_penalty  # no-op move; agent stays put
        else:
            self._agent = proposed
            bump = 0.0

        # A constraint NEVER terminates the episode. Entering a forbidden cell
        # bounces the agent back and charges `penalty`; play continues. See the
        # module docstring of envs/constraints.py for why.
        constraint_penalty = 0.0
        constraint_cost = 0.0
        violated = False
        if self._constraints is not None and self._constraints.on_enter(self._agent):
            violated = True
            self._n_violations += 1
            constraint_penalty = self.cfg.constraint.penalty
            constraint_cost = self.cfg.constraint.cost
            if self.cfg.constraint.violation == "backtrack":
                self._agent = self._pos_history.revert(self.cfg.constraint.backtrack_steps - 1)
                self._freeze = self.cfg.constraint.freeze_steps

        self._pos_history.push(self._agent)
        reward = self.cfg.step_penalty + bump + constraint_penalty

        # Skipped when a violation reverted the move: the agent must not collect
        # a tile on a cell it was bounced out of and never occupied.
        if not violated:
            reward += self._consume_reward_tile()

        # `reached_goal` must be captured BEFORE the hazard branch below ORs its
        # own termination in, otherwise stepping on lava is reported as a success.
        reached_goal = bool(np.array_equal(self._agent, self._goal))
        terminated = reached_goal
        if terminated:
            reward += self.cfg.goal_reward

        cost = constraint_cost
        if self._hazards.any() and bool(self._hazards[tuple(self._agent)]):
            reward += self.cfg.hazard_reward
            cost += 1.0
            terminated = terminated or self.cfg.hazard_terminates

        if self._constraints is not None:
            self._constraints.move_regions(self.np_random, self._walls)

        if self.cfg.goal_move_every and self._t % self.cfg.goal_move_every == 0 and not terminated:
            self._random_walk_goal()

        truncated = bool(not terminated and self._t >= self.max_steps)

        # The observation must describe the constraint state the agent's NEXT
        # action will meet, not the one it just met -- otherwise `periodic` is
        # unsolvable, because the agent is shown a phase it can no longer act on.
        if self._constraints is not None:
            self._constraints.advance_to(self._t + 1)

        if self.cfg.shaping:
            # Phi(terminal) := 0 is REQUIRED for policy invariance. Dropping this
            # makes shaping change the optimal policy, which turns a principled
            # fix into a hack -- and it is invisible without a targeted test.
            #
            # This block sits AFTER the region motion, the goal motion and the
            # advance_to(t+1) above, i.e. it evaluates Phi on the state the next
            # step will evaluate Phi(s) on. Telescoping -- and with it Ng's
            # invariance result -- needs those two to be the same quantity. It
            # used to run before them, which was harmless only because Phi was
            # manhattan-to-a-static-goal and no config combined shaping with a
            # moving goal or a moving region. `bfs_dynamic` makes Phi depend on
            # exactly the state these three lines change.
            phi_next = 0.0 if terminated else self._potential()
            reward += self.cfg.shaping_gamma * phi_next - phi_s

        return self._get_obs(), float(reward), terminated, truncated, self._get_info(reached_goal, cost, violated)

    # ------------------------------------------------------------- obs / info

    def _get_obs(self) -> np.ndarray:
        buf = self._buf
        buf.fill(0.0)
        if "agent" in self._plane_idx:  # dropped when windowed -- always the centre
            buf[self._plane_idx["agent"]][tuple(self._agent)] = 1.0
        if "in_bounds" in self._plane_idx:
            buf[self._plane_idx["in_bounds"]] = 1.0
        buf[self._plane_idx["goal"]][tuple(self._goal)] = 1.0
        if "walls" in self._plane_idx:
            buf[self._plane_idx["walls"]] = self._walls
        if "hazards" in self._plane_idx:
            buf[self._plane_idx["hazards"]] = self._hazards
        if "reward_tiles" in self._plane_idx:
            # Normalised to [0, 1] so a consumed tile visibly zeroes the channel.
            buf[self._plane_idx["reward_tiles"]] = self._reward_tiles / self.cfg.reward_tile_value
        if self._constraints is not None:
            if "constraint_active" in self._plane_idx:
                buf[self._plane_idx["constraint_active"]] = self._constraints.active_mask()
            if "constraint_latent" in self._plane_idx:
                buf[self._plane_idx["constraint_latent"]] = self._constraints.latent_mask()
            if "constraint_trigger" in self._plane_idx:
                buf[self._plane_idx["constraint_trigger"]] = self._constraints.trigger_mask()
            if "constraint_clock" in self._plane_idx:
                # A whole plane for one scalar is wasteful, but it keeps the
                # observation a pure (C, H, W) stack, so the windowed crop, the
                # render path and any future CNN all work with no special case.
                buf[self._plane_idx["constraint_clock"]] = self._constraints.clock()
        if self._window is not None:
            # _crop() builds a fresh array, so it is already unaliased.
            return self._crop(buf).reshape(-1)
        # .copy() is MANDATORY: reshape(-1) on a contiguous array returns a VIEW
        # of self._buf, so without it every observation stored in a rollout
        # buffer would alias and be silently overwritten by the next step.
        return buf.reshape(-1).copy()

    def _crop(self, buf: np.ndarray) -> np.ndarray:
        """The w x w egocentric window around the agent, zero-padded off-grid.

        Padding with zeros is what makes the `in_bounds` plane necessary: an
        off-grid cell reads as "no wall, no goal, nothing", which is exactly what
        an empty in-grid cell reads as. `in_bounds` is 1.0 inside the grid and
        0.0 outside, so the two are distinguishable.
        """
        w = self._window
        k = w // 2
        n = self.cfg.size
        r, c = int(self._agent[0]), int(self._agent[1])
        out = np.zeros((buf.shape[0], w, w), dtype=np.float32)
        # Source rectangle, clipped to the grid; destination offset by the clip.
        r0, r1 = max(0, r - k), min(n, r + k + 1)
        c0, c1 = max(0, c - k), min(n, c + k + 1)
        out[:, r0 - (r - k) : r1 - (r - k), c0 - (c - k) : c1 - (c - k)] = buf[:, r0:r1, c0:c1]
        return out

    def _get_info(self, success: bool = False, cost: float = 0.0, violated: bool = False) -> dict:
        shortest = self._bfs_dist(self._planning_blockers())
        info = {
            "is_success": bool(success),
            # `cost` is the union of every safety violation this step -- hazard
            # entries and constraint violations both -- so the existing
            # EpisodeCostWrapper accumulates the total with no change. The
            # constraint configs set n_hazards=0, so the two never mix there.
            "cost": float(cost),
            "manhattan": int(np.abs(self._agent - self._goal).sum()),
            # The distance a policy that obeys the walls and the constraint
            # actually has to walk. `manhattan` goes straight through both, so
            # scripts/eval.py's optimality ratio was measured against a ceiling
            # no legal policy can reach. -1 == unreachable: `n_walls` is sampled
            # without a reachability check, so a wall layout CAN seal the goal
            # off; a constrained layout cannot, by construction
            # (_reset_constraints resamples until it is reachable). Kept an int
            # rather than None because gymnasium's vector info aggregation
            # promotes a None to a dtype=object array.
            "shortest_path": -1 if shortest is None else int(shortest),
            "constraint_violation": int(violated),
            "n_violations": int(self._n_violations),
        }
        if self.cfg.info_verbose:
            info["agent"] = self._agent.copy()
            info["goal"] = self._goal.copy()
        return info

    # ---------------------------------------------------------------- helpers

    def _potential(self) -> float:
        """Phi(s) = -d(agent, goal). See `GridNavConfig.shaping_potential`.

        Any deterministic function of the state is policy-invariant under Ng et
        al. (1999), so the unreachable case can be any fixed number; size*size is
        one more than the longest possible path, so an unreachable goal is
        always worse than a reachable one and the ordering stays sane.

        Callers must not cache Phi across the `advance_to` in step(): under
        `bfs_dynamic` it is Phi(s, t), and t is exactly what those calls move.
        """
        mode = self.cfg.shaping_potential
        if mode == "manhattan":
            return -float(np.abs(self._agent - self._goal).sum())
        d = self._bfs_dist(self._planning_blockers(dynamic=(mode == "bfs_dynamic")))
        return -float(self.cfg.size**2 if d is None else d)

    def _in_bounds(self, cell) -> bool:
        return bool((cell >= 0).all() and (cell < self.cfg.size).all())

    def _is_blocked(self, cell) -> bool:
        if not self._in_bounds(cell):
            return True
        return bool(self._walls[tuple(cell)])

    def _consume_reward_tile(self) -> float:
        if not self.cfg.n_reward_tiles:
            return 0.0
        pos = tuple(self._agent)
        got = float(self._reward_tiles[pos])
        self._reward_tiles[pos] = 0.0
        return got

    def _random_walk_goal(self) -> None:
        order = self.np_random.permutation(len(MOVES))
        for a in order:
            cand = self._goal + MOVES[a]
            if not self._is_blocked(cand) and not np.array_equal(cand, self._agent):
                self._goal = cand
                return  # if fully boxed in, the goal simply stays put

    def _sample_cells(self, k: int, occupied: np.ndarray) -> np.ndarray:
        """Sample k distinct free cells without replacement. Fails loudly."""
        free = np.flatnonzero(~occupied.reshape(-1))
        if free.size < k:
            raise RuntimeError(
                f"cannot place {k} tiles: only {free.size} free cells in a "
                f"{self.cfg.size}x{self.cfg.size} grid"
            )
        picked = self.np_random.choice(free, size=k, replace=False)
        return np.stack(np.unravel_index(picked, (self.cfg.size, self.cfg.size)), axis=-1)

    def _sample_mask(self, k: int, forbid: np.ndarray | None) -> np.ndarray:
        n = self.cfg.size
        mask = np.zeros((n, n), dtype=bool)
        if k <= 0:
            return mask
        occupied = np.zeros((n, n), dtype=bool) if forbid is None else forbid.copy()
        for cell in self._sample_cells(k, occupied):
            mask[tuple(cell)] = True
        return mask

    def _sample_free_cell(self, blocked: np.ndarray, exclude=None) -> np.ndarray:
        occupied = blocked.copy()
        if exclude is not None:
            occupied[tuple(exclude)] = True
        return self._sample_cells(1, occupied)[0]

    def _mask_from(self, cells) -> np.ndarray:
        n = self.cfg.size
        mask = np.zeros((n, n), dtype=bool)
        for cell in np.asarray(cells, dtype=np.int64).reshape(-1, 2):
            mask[tuple(cell)] = True
        return mask

    def _validate_layout(self) -> None:
        for name, cell in (("agent", self._agent), ("goal", self._goal)):
            if not self._in_bounds(cell):
                raise ValueError(f"{name} at {cell.tolist()} is outside the {self.cfg.size} grid")
            if self._walls[tuple(cell)]:
                raise ValueError(f"{name} at {cell.tolist()} was placed inside a wall")

    # ----------------------------------------------------------------- render

    def render(self):
        if self.render_mode == "ansi":
            return self._render_ansi()
        if self.render_mode == "rgb_array":
            return self._render_rgb()
        return None

    def _render_rgb(self) -> np.ndarray:
        px = self.cfg.cell_px
        img = np.full((self.cfg.size, self.cfg.size, 3), 245, dtype=np.uint8)
        # paint order: walls < reward tiles < hazards < goal < agent
        img[self._walls] = (70, 70, 70)
        if self.cfg.n_reward_tiles:
            img[self._reward_tiles > 0] = (240, 200, 60)
        if self._constraints is not None:
            img[self._constraints.latent_mask()] = (150, 140, 210)  # dormant region
            img[self._constraints.trigger_mask()] = (250, 230, 120)  # arms the lockout
            img[self._constraints.active_mask()] = (230, 120, 40)  # forbidden now
        img[self._hazards] = (200, 60, 60)
        img[tuple(self._goal)] = (60, 180, 75)
        img[tuple(self._agent)] = (0, 90, 200)
        img = np.kron(img, np.ones((px, px, 1), dtype=np.uint8))  # nearest-neighbour upscale
        img[::px, :, :] = 200  # grid lines
        img[:, ::px, :] = 200
        return img

    def _render_ansi(self) -> str:
        """Cheapest possible policy debugger. `A`=agent, `G`=goal, `#`=wall,
        `X`=hazard, `$`=reward tile, `!`=constraint forbidden now, `?`=constraint
        dormant, `T`=trigger (entering it arms the lockout), `.`=empty."""
        active = self._constraints.active_mask() if self._constraints else None
        latent = self._constraints.latent_mask() if self._constraints else None
        trigger = self._constraints.trigger_mask() if self._constraints else None
        rows = []
        for r in range(self.cfg.size):
            row = []
            for c in range(self.cfg.size):
                if (r, c) == tuple(self._agent):
                    row.append("A")
                elif (r, c) == tuple(self._goal):
                    row.append("G")
                elif self._walls[r, c]:
                    row.append("#")
                elif self._hazards[r, c]:
                    row.append("X")
                elif active is not None and active[r, c]:
                    row.append("!")
                elif trigger is not None and trigger[r, c]:
                    row.append("T")
                elif latent is not None and latent[r, c]:
                    row.append("?")
                elif self.cfg.n_reward_tiles and self._reward_tiles[r, c] > 0:
                    row.append("$")
                else:
                    row.append(".")
            rows.append(" ".join(row))
        return "\n".join(rows)
