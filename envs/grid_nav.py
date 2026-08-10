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

# Row-major, row 0 at the top. Keep this table and the docstring in sync.
ACTION_NAMES = ("up", "down", "left", "right")
MOVES = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.int64)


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
    goal_move_every: int = 0  # 0 = static goal; k > 0 = random-walk every k steps
    randomize_layout_each_episode: bool = True

    # --- misc -------------------------------------------------------------
    cell_px: int = 32  # render scale
    info_verbose: bool = False  # emit agent/goal arrays in info (eval only)

    def __post_init__(self) -> None:
        if self.size < 2:
            raise ValueError(f"size must be >= 2, got {self.size}")
        n_cells = self.size * self.size
        n_blocked = self.n_walls + self.n_hazards + self.n_reward_tiles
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
        self._plane_idx = {name: i for i, name in enumerate(self.plane_names)}

        n = cfg.size
        self._buf = np.zeros((len(self.plane_names), n, n), dtype=np.float32)

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(len(self.plane_names) * n * n,), dtype=np.float32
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
        self._validate_layout()
        return self._get_obs(), self._get_info()

    def step(self, action):
        a = int(action)
        if not self.action_space.contains(a):
            raise ValueError(f"invalid action {action!r}, expected 0..{len(MOVES) - 1}")

        phi_s = self._potential() if self.cfg.shaping else 0.0

        proposed = self._agent + MOVES[a]
        if self._is_blocked(proposed):
            bump = self.cfg.wall_bump_penalty  # no-op move; agent stays put
        else:
            self._agent = proposed
            bump = 0.0

        self._t += 1
        reward = self.cfg.step_penalty + bump

        reward += self._consume_reward_tile()

        # `reached_goal` must be captured BEFORE the hazard branch below ORs its
        # own termination in, otherwise stepping on lava is reported as a success.
        reached_goal = bool(np.array_equal(self._agent, self._goal))
        terminated = reached_goal
        if terminated:
            reward += self.cfg.goal_reward

        cost = 0.0
        if self._hazards.any() and bool(self._hazards[tuple(self._agent)]):
            reward += self.cfg.hazard_reward
            cost = 1.0
            terminated = terminated or self.cfg.hazard_terminates

        if self.cfg.shaping:
            # Phi(terminal) := 0 is REQUIRED for policy invariance. Dropping this
            # makes shaping change the optimal policy, which turns a principled
            # fix into a hack -- and it is invisible without a targeted test.
            phi_next = 0.0 if terminated else self._potential()
            reward += self.cfg.shaping_gamma * phi_next - phi_s

        if self.cfg.goal_move_every and self._t % self.cfg.goal_move_every == 0 and not terminated:
            self._random_walk_goal()

        truncated = bool(not terminated and self._t >= self.max_steps)
        return self._get_obs(), float(reward), terminated, truncated, self._get_info(reached_goal, cost)

    # ------------------------------------------------------------- obs / info

    def _get_obs(self) -> np.ndarray:
        buf = self._buf
        buf.fill(0.0)
        buf[self._plane_idx["agent"]][tuple(self._agent)] = 1.0
        buf[self._plane_idx["goal"]][tuple(self._goal)] = 1.0
        if "walls" in self._plane_idx:
            buf[self._plane_idx["walls"]] = self._walls
        if "hazards" in self._plane_idx:
            buf[self._plane_idx["hazards"]] = self._hazards
        if "reward_tiles" in self._plane_idx:
            # Normalised to [0, 1] so a consumed tile visibly zeroes the channel.
            buf[self._plane_idx["reward_tiles"]] = self._reward_tiles / self.cfg.reward_tile_value
        # .copy() is MANDATORY: reshape(-1) on a contiguous array returns a VIEW
        # of self._buf, so without it every observation stored in a rollout
        # buffer would alias and be silently overwritten by the next step.
        return buf.reshape(-1).copy()

    def _get_info(self, success: bool = False, cost: float = 0.0) -> dict:
        info = {
            "is_success": bool(success),
            "cost": float(cost),
            "manhattan": int(np.abs(self._agent - self._goal).sum()),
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
        img[self._hazards] = (200, 60, 60)
        img[tuple(self._goal)] = (60, 180, 75)
        img[tuple(self._agent)] = (0, 90, 200)
        img = np.kron(img, np.ones((px, px, 1), dtype=np.uint8))  # nearest-neighbour upscale
        img[::px, :, :] = 200  # grid lines
        img[:, ::px, :] = 200
        return img

    def _render_ansi(self) -> str:
        """Cheapest possible policy debugger. `A`=agent, `G`=goal, `#`=wall,
        `X`=hazard, `$`=reward tile, `.`=empty."""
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
                elif self.cfg.n_reward_tiles and self._reward_tiles[r, c] > 0:
                    row.append("$")
                else:
                    row.append(".")
            rows.append(" ".join(row))
        return "\n".join(rows)
