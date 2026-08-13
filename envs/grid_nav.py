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

GOAL_MOVE_MODES = ("random_walk", "patrol_row", "patrol_col", "flee")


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
    # Phi(s) = -manhattan(agent, goal). Policy-invariant ONLY if
    # shaping_gamma == the agent's gamma AND Phi(terminal) == 0. Both are
    # enforced (the latter here, the former by an assert in ppo/config.py).
    shaping: bool = False
    shaping_gamma: float = 0.99

    # --- difficulty ramp (all off in v0) ----------------------------------
    n_walls: int = 0
    wall_bump_penalty: float = 0.0
    n_hazards: int = 0
    hazard_reward: float = -1.0
    hazard_terminates: bool = True
    n_reward_tiles: int = 0
    reward_tile_value: float = 0.25
    goal_move_every: int = 0  # 0 = static goal; k > 0 = the goal moves every k steps
    goal_move_mode: str = "random_walk"  # random_walk | patrol_row | patrol_col | flee
    goal_move_steps: int = 1  # cells per move event
    # Goal speed is goal_move_steps / goal_move_every. Two knobs rather than one
    # because `goal_move_every` alone saturates at 1 cell per step -- and
    # RESULTS.md section 3 found the performance cliff is exactly THERE (k=2 ->
    # optimality 0.998, k=1 -> 0.424), so the interesting region is past it.
    randomize_layout_each_episode: bool = True

    # --- soft constraints (see envs/constraints.py) -----------------------
    # Nested, so YAML is `env: {constraint: {kind: static}}` and the CLI is
    # `--env.constraint.kind static`. Defaults to kind="none", which disables
    # the subsystem entirely -- no planes, no reward terms, no RNG draws.
    constraint: ConstraintConfig = field(default_factory=ConstraintConfig)

    # --- partial observability --------------------------------------------
    obs_window: int | None = None
    """None = the full grid. An odd w >= 3 gives a w x w egocentric crop.

    The agent sees only its own neighbourhood, so on an 8x8 grid with a randomly
    placed goal a w=3 window shows the goal about 14% of the time. That is a
    genuine POMDP, and a plain MLP has no memory to compensate -- which is the
    experiment, not a defect. `Args.frame_stack` is the mitigation to compare
    against."""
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
        if self.goal_move_mode not in GOAL_MOVE_MODES:
            raise ValueError(
                f"goal_move_mode must be one of {GOAL_MOVE_MODES}, got {self.goal_move_mode!r}"
            )
        if self.goal_move_steps < 1:
            raise ValueError(f"goal_move_steps must be >= 1, got {self.goal_move_steps}")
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

        # Partial observability: an egocentric crop. The agent plane is dropped
        # (the agent is always the crop centre, so it carries no information and
        # would waste w*w inputs) and replaced by an in-bounds mask, without
        # which "wall" and "off the map" are indistinguishable -- a different
        # task from the one intended.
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
        self._goal_patrol_sign = 1

        n = cfg.size
        # The buffer is always full-grid; the crop is taken from it at the end of
        # _get_obs, so every plane is written the same way whether or not the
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

    # ------------------------------------------------------------------ core

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)  # seeds self.np_random -- must come first
        options = options or {}
        n = self.cfg.size

        if self.cfg.randomize_layout_each_episode or not self._walls.any():
            self._walls = self._sample_mask(self.cfg.n_walls, forbid=None)
            self._hazards = self._sample_mask(self.cfg.n_hazards, forbid=self._walls)

        blocked = self._walls | self._hazards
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
        self._goal_patrol_sign = 1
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
        """Breadth-first search from the agent to the goal over unblocked cells."""
        n = self.cfg.size
        start, goal = tuple(self._agent), tuple(self._goal)
        if blocked[start] or blocked[goal]:
            return False
        seen = np.zeros((n, n), dtype=bool)
        seen[start] = True
        frontier = [start]
        while frontier:
            nxt = []
            for cell in frontier:
                if cell == goal:
                    return True
                for move in MOVES:
                    r, c = cell[0] + move[0], cell[1] + move[1]
                    if 0 <= r < n and 0 <= c < n and not seen[r, c] and not blocked[r, c]:
                        seen[r, c] = True
                        nxt.append((r, c))
            frontier = nxt
        return False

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

        if self.cfg.shaping:
            # Phi(terminal) := 0 is REQUIRED for policy invariance. Dropping this
            # makes shaping change the optimal policy, which turns a principled
            # fix into a hack -- and it is invisible without a targeted test.
            phi_next = 0.0 if terminated else self._potential()
            reward += self.cfg.shaping_gamma * phi_next - phi_s

        if self._constraints is not None:
            self._constraints.move_regions(self.np_random, self._walls)

        if self.cfg.goal_move_every and self._t % self.cfg.goal_move_every == 0 and not terminated:
            self._move_goal()

        truncated = bool(not terminated and self._t >= self.max_steps)

        # The observation must describe the constraint state the agent's NEXT
        # action will meet, not the one it just met -- otherwise `periodic` is
        # unsolvable, because the agent is shown a phase it can no longer act on.
        if self._constraints is not None:
            self._constraints.advance_to(self._t + 1)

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
        an empty in-grid cell reads as. `in_bounds` is 1.0 inside the grid and 0.0
        outside, so the two are distinguishable.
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
        info = {
            "is_success": bool(success),
            # `cost` is the union of every safety violation this step -- hazard
            # entries and constraint violations both -- so the existing
            # EpisodeCostWrapper accumulates the total with no change. The
            # constraint configs set n_hazards=0, so the two never mix there.
            "cost": float(cost),
            "manhattan": int(np.abs(self._agent - self._goal).sum()),
            "constraint_violation": int(violated),
            "n_violations": int(self._n_violations),
        }
        if self.cfg.info_verbose:
            info["agent"] = self._agent.copy()
            info["goal"] = self._goal.copy()
        return info

    # ---------------------------------------------------------------- helpers

    def _potential(self) -> float:
        return -float(np.abs(self._agent - self._goal).sum())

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

    def _move_goal(self) -> None:
        """Advance the goal by `goal_move_steps` cells in the configured mode.

        Every mode obeys the same legality rule -- never onto a wall, out of
        bounds, or onto the agent -- and every mode leaves the goal put rather
        than failing when it is boxed in.

        `random_walk` with `goal_move_steps=1` is the ORIGINAL behaviour, RNG
        draw for RNG draw, so RESULTS.md section 3's moving-goal numbers are
        still reproducible. `tests/test_dynamic_goal.py` pins that.

        A random walk commits to ONE direction per move event and repeats it,
        rather than re-sampling per cell. Re-sampling makes `goal_move_steps` a
        diffusion knob instead of a speed knob, and diffusion is *easier* to
        catch: measured with a greedy-chase heuristic on 5x5, re-sampling twice
        per step scored 100% against 52% for a single step, because two
        independent moves frequently cancel. Committing to a direction moves the
        goal `goal_move_steps` cells and is genuinely faster.

        `flee` re-decides each sub-step by design -- fleeing is reactive, and every
        sub-step still increases the distance, so it is speed either way.
        """
        mode = self.cfg.goal_move_mode
        k = max(1, self.cfg.goal_move_steps)
        if mode == "random_walk":
            self._step_goal_random(repeat=k)
        elif mode == "flee":
            for _ in range(k):
                self._step_goal_flee()
        else:
            axis = 0 if mode == "patrol_row" else 1
            for _ in range(k):
                self._step_goal_patrol(axis=axis)

    def _goal_can_occupy(self, cand) -> bool:
        return not self._is_blocked(cand) and not np.array_equal(cand, self._agent)

    def _step_goal_random(self, repeat: int = 1) -> None:
        # Exactly ONE permutation draw per move event, whatever `repeat` is --
        # the same number the original _random_walk_goal made, which is what
        # keeps RESULTS.md section 3 reproducible.
        order = self.np_random.permutation(len(MOVES))
        for a in order:
            cand = self._goal + MOVES[a]
            if self._goal_can_occupy(cand):
                self._goal = cand
                # Carry on in the SAME direction for the rest of the event.
                for _ in range(repeat - 1):
                    cand = self._goal + MOVES[a]
                    if not self._goal_can_occupy(cand):
                        break
                    self._goal = cand
                return  # if fully boxed in, the goal simply stays put

    def _step_goal_flee(self) -> None:
        """Move to the legal neighbour furthest from the agent -- a pursuit task.

        Ties are broken by np_random rather than by move order, or the goal would
        drift along a fixed diagonal and the task would be easier than it looks.
        """
        best, best_d = None, -1
        for a in self.np_random.permutation(len(MOVES)):
            cand = self._goal + MOVES[a]
            if not self._goal_can_occupy(cand):
                continue
            d = int(np.abs(cand - self._agent).sum())
            if d > best_d:
                best, best_d = cand, d
        # Only move if it does not bring the goal CLOSER; standing still is a
        # legitimate flee when the agent has it cornered.
        if best is not None and best_d >= int(np.abs(self._goal - self._agent).sum()):
            self._goal = best

    def _step_goal_patrol(self, axis: int) -> None:
        """Sweep along one axis, reversing at a wall or the edge.

        Deterministic motion is LEARNABLE where a random walk is not, which is
        what separates "the goal moves" from "the goal is unpredictable".
        """
        for _ in range(2):  # try the current direction, then the reverse
            delta = np.zeros(2, dtype=np.int64)
            delta[axis] = self._goal_patrol_sign
            cand = self._goal + delta
            if self._goal_can_occupy(cand):
                self._goal = cand
                return
            self._goal_patrol_sign *= -1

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
