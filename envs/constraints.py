"""Soft, non-terminating constraints for GridNav.

Why non-terminating
-------------------
`RESULTS.md` §3 records hazards as the one config this PPO does not solve: 45%
greedy success, negative optimality, and `explained_variance` peaking at 0.37
against 0.87 on v0. Hazards *terminate*, so the return distribution is bimodal
(+0.9 or -1.0) and a critic cannot fit a bimodal target from state alone. That
0.37 is the measurement of the problem.

Every constraint here is soft: entering a forbidden cell bounces the agent back
and charges a penalty, and the episode continues. `terminated` is never set by a
constraint -- `tests/test_constraints.py` pins that, and it is the single most
load-bearing property in this file.

Four kinds
----------
* ``static``          -- fixed forbidden regions.
* ``trigger_lockout`` -- entering a trigger cell forbids the regions, either for
                         the rest of the episode (``lockout_horizon=0``) or for
                         exactly ``lockout_horizon`` steps.
* ``moving``          -- the forbidden regions random-walk or patrol.
* ``periodic``        -- the regions are forbidden only while ``(t % period) < duty``.

Observability, and why the engine is always one step ahead
----------------------------------------------------------
A constraint whose state is not observable turns an MDP into a POMDP by accident.
The engine exposes `active_mask`, `latent_mask` and `clock` as observation
planes, all on by default.

For that to actually be Markov the observation must describe the constraint state
the agent's *next* action will meet, not the one it just met. So `GridNavEnv`
calls `advance_to(t + 1)` after the step's mechanics and before building the
observation. Rendering the current step's mask instead would make `periodic`
silently unsolvable: the agent would be shown a phase it can no longer act on.
`advance_to` is idempotent, so calling it twice per step is harmless.

The one invariant that matters
------------------------------
When ``kind == "none"`` the engine is NEVER INSTANTIATED by `GridNavEnv`, so it
draws no random numbers and contributes no planes. Adding a single `np_random`
draw outside that gate would shift the whole stream and silently invalidate every
number in `RESULTS.md`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

# Row-major, row 0 at the top -- the same table as `grid_nav.MOVES`. Duplicated
# rather than imported because grid_nav imports this module.
_MOVES = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.int64)

KINDS = ("none", "static", "trigger_lockout", "moving", "periodic")
VIOLATIONS = ("backtrack", "penalty_only")
MOVE_MODES = ("random_walk", "patrol_row", "patrol_col")


@dataclass
class ConstraintConfig:
    """All constraint tunables. ``kind="none"`` disables the whole subsystem.

    Nested on `GridNavConfig`, so YAML says ``env: {constraint: {kind: static}}``
    and the CLI says ``--env.constraint.kind static``. `ppo/config.py::_merge`
    already recurses into nested dataclasses and still raises on unknown keys.
    """

    kind: str = "none"  # none | static | trigger_lockout | moving | periodic

    # --- geometry ---------------------------------------------------------
    n_regions: int = 2  # number of forbidden regions
    region_size: int = 1  # k -> each region is a k x k block

    # --- layout entropy (diagnostic) --------------------------------------
    # By default the regions are RESAMPLED every episode, which is what makes
    # `static` hard: `c_static` draws from 145,111,680 layouts and sees each one
    # about once in 26k training episodes (0.018% coverage). Setting this True
    # freezes them to a single draw, collapsing the layout count to exactly
    # `c_none`'s 4,032 (agent x goal) while leaving the difficulty distribution
    # untouched -- which is the controlled comparison. The draw comes from its
    # own `np.random.default_rng(freeze_seed)`, NOT from the env's `np_random`,
    # so it is identical in training and in evaluation regardless of how each
    # episode is seeded, and so that with the flag off not one draw moves.
    freeze_regions: bool = False
    freeze_seed: int = 0  # which single layout, when freeze_regions is True

    # --- what a violation does -------------------------------------------
    violation: str = "backtrack"  # backtrack | penalty_only
    backtrack_steps: int = 1  # cells reverted along the position history
    freeze_steps: int = 0  # extra steps the agent loses after a violation
    penalty: float = -1.0  # reward added on violation
    cost: float = 1.0  # info["cost"] added on violation

    # --- trigger_lockout --------------------------------------------------
    n_triggers: int = 1
    lockout_horizon: int = 0  # 0 = rest of episode; T > 0 = exactly T steps

    # --- moving -----------------------------------------------------------
    move_every: int = 2
    move_mode: str = "random_walk"  # random_walk | patrol_row | patrol_col

    # --- periodic ---------------------------------------------------------
    period: int = 6
    duty: int = 3  # active while (t % period) < duty

    # --- observability ----------------------------------------------------
    observe_active: bool = True
    observe_latent: bool = True
    observe_trigger: bool = True
    observe_clock: bool = True

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"constraint.kind must be one of {KINDS}, got {self.kind!r}")
        if self.violation not in VIOLATIONS:
            raise ValueError(
                f"constraint.violation must be one of {VIOLATIONS}, got {self.violation!r}"
            )
        if self.move_mode not in MOVE_MODES:
            raise ValueError(
                f"constraint.move_mode must be one of {MOVE_MODES}, got {self.move_mode!r}"
            )
        if self.kind == "none":
            return
        if self.n_regions < 1:
            raise ValueError(f"constraint.n_regions must be >= 1, got {self.n_regions}")
        if self.region_size < 1:
            raise ValueError(f"constraint.region_size must be >= 1, got {self.region_size}")
        if self.backtrack_steps < 1:
            raise ValueError(
                f"constraint.backtrack_steps must be >= 1, got {self.backtrack_steps}"
            )
        if self.freeze_steps < 0:
            raise ValueError(f"constraint.freeze_steps must be >= 0, got {self.freeze_steps}")
        if self.lockout_horizon < 0:
            raise ValueError(
                f"constraint.lockout_horizon must be >= 0, got {self.lockout_horizon}"
            )
        if self.kind == "trigger_lockout" and self.n_triggers < 1:
            raise ValueError(f"constraint.n_triggers must be >= 1, got {self.n_triggers}")
        if self.kind == "moving" and self.move_every < 1:
            raise ValueError(f"constraint.move_every must be >= 1, got {self.move_every}")
        if self.kind == "periodic":
            if self.period < 1:
                raise ValueError(f"constraint.period must be >= 1, got {self.period}")
            if not 0 <= self.duty <= self.period:
                raise ValueError(
                    f"constraint.duty must be in [0, period={self.period}], got {self.duty}"
                )

    @property
    def enabled(self) -> bool:
        return self.kind != "none"

    @property
    def n_cells(self) -> int:
        """Cells the constraint occupies, for the fits-in-the-grid check."""
        if not self.enabled:
            return 0
        n = self.n_regions * self.region_size**2
        if self.kind == "trigger_lockout":
            n += self.n_triggers
        return n

    @property
    def has_latent_state(self) -> bool:
        """Can a region be dormant -- passable now, forbidden later?

        `static` and `moving` regions are always armed, so their latent plane
        would be constant zero -- a dead input the policy must learn to ignore.
        Only emit it where it carries information.
        """
        return self.kind in ("trigger_lockout", "periodic")

    @property
    def has_triggers(self) -> bool:
        """Only `trigger_lockout` has cells whose ENTRY arms the constraint."""
        return self.kind == "trigger_lockout"

    @property
    def has_clock(self) -> bool:
        """Is there a time-varying scalar worth reporting?

        Same argument as `has_latent_state`: `static` and `moving` have none.
        """
        return self.kind in ("trigger_lockout", "periodic")

    def plane_names(self) -> list[str]:
        """Observation planes this configuration contributes, in fixed order."""
        if not self.enabled:
            return []
        names = []
        if self.observe_active:
            names.append("constraint_active")
        if self.observe_latent and self.has_latent_state:
            names.append("constraint_latent")
        if self.observe_trigger and self.has_triggers:
            names.append("constraint_trigger")
        if self.observe_clock and self.has_clock:
            names.append("constraint_clock")
        return names


class ConstraintEngine:
    """Owns all constraint state for one episode.

    Instantiated by `GridNavEnv.__init__` only when ``cfg.constraint.enabled``.
    Every method that consumes randomness takes `np_random` explicitly, so the
    env keeps sole ownership of the seeded generator.

    Lock bookkeeping is a single absolute expiry step rather than a per-region
    countdown: all regions lock together (the task is "enter A, then B is
    closed"), and an absolute step index cannot drift by one the way a decrement
    scattered across `tick` can.

    ``_lock_until`` is ``None`` when nothing is locked, ``-1`` for "locked for the
    rest of the episode", and otherwise the last step index on which the regions
    are still forbidden.
    """

    def __init__(self, cfg: ConstraintConfig, size: int) -> None:
        self.cfg = cfg
        self.size = size
        self._regions: list[np.ndarray] = []
        self._frozen: list[np.ndarray] | None = None
        self._triggers = np.zeros((size, size), dtype=bool)
        self._lock_until: int | None = None
        self._fired = False
        self._patrol_sign = 1
        self._t = 0
        self._active = np.zeros((size, size), dtype=bool)

    # ------------------------------------------------------------------ setup

    def reset(
        self,
        np_random: np.random.Generator,
        walls: np.ndarray,
        hazards: np.ndarray,
        agent: np.ndarray,
        goal: np.ndarray,
    ) -> None:
        """Sample regions (and triggers) into free cells and reset all state."""
        cfg = self.cfg
        occupied = (walls | hazards).copy()
        occupied[tuple(agent)] = True
        occupied[tuple(goal)] = True

        if cfg.freeze_regions:
            # The frozen draw is placed BEFORE the agent and the goal (see
            # GridNavEnv.reset, which unions frozen_mask() into `blocked`), so it
            # cannot collide with them and needs no resampling here.
            self._regions = [r.copy() for r in self.frozen_regions(walls, hazards)]
            for block in self._regions:
                occupied |= block
        else:
            self._regions = []
            for _ in range(cfg.n_regions):
                block = self._sample_block(np_random, occupied, cfg.region_size)
                self._regions.append(block)
                occupied |= block

        self._triggers = np.zeros((self.size, self.size), dtype=bool)
        if cfg.kind == "trigger_lockout":
            for _ in range(cfg.n_triggers):
                cell = self._sample_free_cell(np_random, occupied)
                self._triggers[tuple(cell)] = True
                occupied[tuple(cell)] = True

        # Lockout regions start dormant; every other kind starts armed.
        self._lock_until = None if cfg.kind == "trigger_lockout" else -1
        self._fired = False
        self._patrol_sign = 1
        self._t = 0
        self._recompute_active()

    def frozen_regions(self, walls: np.ndarray, hazards: np.ndarray) -> list[np.ndarray]:
        """The single frozen layout, sampled once and cached forever.

        Drawn from a private `default_rng(freeze_seed)` rather than the env's
        `np_random` for two reasons. It keeps the frozen layout identical between
        a training run and `scripts/eval.py` (which seeds every episode
        separately, and would otherwise redraw the "frozen" regions each
        episode), and it consumes nothing from `np_random`, so the golden
        transition-stream invariant cannot move when the flag is off.

        Only walls and hazards are excluded here -- the agent and the goal do not
        exist yet at this point, which is exactly the inversion this flag needs:
        the layout is fixed first and the agent/goal are then placed around it.
        """
        if self._frozen is None:
            rng = np.random.default_rng(self.cfg.freeze_seed)
            occupied = (walls | hazards).copy()
            frozen = []
            for _ in range(self.cfg.n_regions):
                block = self._sample_block(rng, occupied, self.cfg.region_size)
                frozen.append(block)
                occupied |= block
            self._frozen = frozen
        return self._frozen

    def frozen_mask(self, walls: np.ndarray, hazards: np.ndarray) -> np.ndarray:
        """`frozen_regions` flattened to one boolean mask, for GridNavEnv.reset."""
        mask = np.zeros((self.size, self.size), dtype=bool)
        for block in self.frozen_regions(walls, hazards):
            mask |= block
        return mask

    def _sample_block(
        self, np_random: np.random.Generator, occupied: np.ndarray, k: int
    ) -> np.ndarray:
        """A k x k block of free cells, placed by its top-left corner."""
        n = self.size
        mask = np.zeros((n, n), dtype=bool)
        if k == 1:
            mask[tuple(self._sample_free_cell(np_random, occupied))] = True
            return mask
        valid = [
            (r, c)
            for r in range(n - k + 1)
            for c in range(n - k + 1)
            if not occupied[r : r + k, c : c + k].any()
        ]
        if not valid:
            raise RuntimeError(
                f"cannot place a {k}x{k} constraint block in a {n}x{n} grid: no free block"
            )
        r, c = valid[int(np_random.integers(len(valid)))]
        mask[r : r + k, c : c + k] = True
        return mask

    def _sample_free_cell(
        self, np_random: np.random.Generator, occupied: np.ndarray
    ) -> np.ndarray:
        free = np.flatnonzero(~occupied.reshape(-1))
        if free.size == 0:
            raise RuntimeError(
                f"cannot place a constraint cell in a {self.size}x{self.size} grid: none free"
            )
        picked = int(np_random.choice(free))
        return np.array(np.unravel_index(picked, (self.size, self.size)), dtype=np.int64)

    # ------------------------------------------------------------------ state

    def _regions_armed(self) -> bool:
        """Are the forbidden regions in force at the engine's current step?"""
        cfg = self.cfg
        if cfg.kind == "trigger_lockout":
            if self._lock_until is None:
                return False
            return self._lock_until == -1 or self._t <= self._lock_until
        if cfg.kind == "periodic":
            return (self._t % cfg.period) < cfg.duty
        return True  # static and moving are always armed

    def _recompute_active(self) -> None:
        active = np.zeros((self.size, self.size), dtype=bool)
        if self._regions_armed():
            for region in self._regions:
                active |= region
        self._active = active

    def advance_to(self, t: int) -> None:
        """Set the engine's current step and recompute the active mask.

        Idempotent. `GridNavEnv` calls this twice per step: once for the step
        being executed, once for ``t + 1`` before rendering the observation.
        """
        self._t = t
        self._recompute_active()

    def active_mask(self) -> np.ndarray:
        """Cells forbidden to enter at the engine's current step."""
        return self._active

    def latent_mask(self) -> np.ndarray:
        """Regions that are passable now but can become forbidden.

        Deliberately does NOT include triggers. The two have opposite meanings --
        entering a trigger is the ACTION THAT CAUSES the lockout, entering a
        dormant region is currently free -- and merging them cost the agent the
        whole task: with 3 2x2 regions and 4 triggers, a single latent plane
        marks 16 of 64 cells with no way to tell which 4 are the dangerous ones.
        The `lock_ep` policy learned nothing (7.5% greedy success against a 29%
        random baseline) and did no better than the deliberately blind control.
        """
        latent = np.zeros((self.size, self.size), dtype=bool)
        if not self._regions_armed():
            for region in self._regions:
                latent |= region
        return latent

    def trigger_mask(self) -> np.ndarray:
        """Trigger cells that have not yet fired. Empty once the lockout is armed."""
        if self._fired:
            return np.zeros((self.size, self.size), dtype=bool)
        return self._triggers

    def clock(self) -> float:
        """A scalar in [0, 1] summarising the time-varying part of the state.

        * ``trigger_lockout``: the remaining lock fraction (1.0 just after the
          trigger, 0.0 once free). A horizon of 0 reads 1.0 for as long as it is
          locked, since "rest of the episode" has no fraction to report.
        * ``periodic``: the phase, ``(t % period) / period``.
        * ``static`` / ``moving``: 0.0 -- nothing time-varying to report.
        """
        cfg = self.cfg
        if cfg.kind == "trigger_lockout":
            if not self._regions_armed():
                return 0.0
            if self._lock_until == -1 or cfg.lockout_horizon == 0:
                return 1.0
            remaining = max(0, self._lock_until - self._t + 1)
            return float(min(remaining, cfg.lockout_horizon)) / float(cfg.lockout_horizon)
        if cfg.kind == "periodic":
            return float(self._t % cfg.period) / float(cfg.period)
        return 0.0

    # ------------------------------------------------------------- per-step

    def on_enter(self, cell) -> bool:
        """Fire any trigger under `cell`; return True if entering it violates.

        Called with the cell the agent is *about* to occupy, after
        `advance_to(t)` for the step being executed. Triggering and violating are
        independent: a trigger cell is not itself forbidden.
        """
        cfg = self.cfg
        pos = tuple(cell)
        if cfg.kind == "trigger_lockout" and self._triggers[pos] and not self._fired:
            self._fired = True
            # -1 = rest of the episode. Otherwise the regions are forbidden on
            # steps t+1 .. t+horizon, which is exactly `horizon` steps.
            self._lock_until = -1 if cfg.lockout_horizon == 0 else self._t + cfg.lockout_horizon
            self._recompute_active()
        return bool(self._active[pos])

    def move_regions(self, np_random: np.random.Generator, walls: np.ndarray) -> None:
        """Advance region motion. Called once per step, after the agent moves."""
        cfg = self.cfg
        if cfg.kind != "moving" or self._t % cfg.move_every != 0:
            return
        if cfg.move_mode == "random_walk":
            for i, region in enumerate(self._regions):
                # Regions must not merge: two of them landing on the same cell
                # would silently reduce the constraint from N regions to N-1 and
                # make the difficulty drift over an episode.
                others = np.zeros_like(region)
                for j, other in enumerate(self._regions):
                    if j != i:
                        others |= other
                for a in np_random.permutation(len(_MOVES)):
                    moved = self._shift(region, _MOVES[a])
                    if moved is not None and not (moved & (walls | others)).any():
                        self._regions[i] = moved
                        break
            self._recompute_active()
            return
        # Deterministic patrol: all regions sweep together and reverse at the
        # first obstruction, so the motion is learnable rather than merely random.
        axis = 0 if cfg.move_mode == "patrol_row" else 1
        delta = np.zeros(2, dtype=np.int64)
        delta[axis] = self._patrol_sign
        shifted = [self._shift(r, delta) for r in self._regions]
        if any(s is None or (s & walls).any() for s in shifted):
            self._patrol_sign *= -1
            delta[axis] = self._patrol_sign
            shifted = [self._shift(r, delta) for r in self._regions]
            if any(s is None or (s & walls).any() for s in shifted):
                return  # boxed in both ways; stay put
        self._regions = [s for s in shifted if s is not None]
        self._recompute_active()

    def _shift(self, mask: np.ndarray, delta: np.ndarray) -> np.ndarray | None:
        """Translate a mask, returning None if any cell would leave the grid."""
        n = self.size
        rows, cols = np.nonzero(mask)
        rows = rows + delta[0]
        cols = cols + delta[1]
        if (rows < 0).any() or (rows >= n).any() or (cols < 0).any() or (cols >= n).any():
            return None
        out = np.zeros((n, n), dtype=bool)
        out[rows, cols] = True
        return out

    # --------------------------------------------------------------- helpers

    def permanent_blockers(self) -> np.ndarray:
        """Cells that can be forbidden for the rest of the episode, worst case.

        ``static`` is the obvious case: the regions never open.

        ``trigger_lockout`` is the subtle one. Its regions are passable until the
        agent arms them, so it is tempting to treat the layout as unconstrained.
        But with ``lockout_horizon=0`` the arming is permanent, and measurement
        showed 3.5% of sampled 8x8 layouts would have the goal sealed off once
        armed. That is an unwinnable episode caused by a single action -- which is
        exactly the terminate-with-penalty dynamic this whole design exists to
        avoid, just wearing a disguise. So the worst case (everything armed) is
        what the reachability check must see.

        ``periodic`` and ``moving`` regions genuinely open up or move away within
        a few steps, so treating them as walls would reject solvable layouts.
        """
        blockers = np.zeros((self.size, self.size), dtype=bool)
        if self.cfg.kind in ("static", "trigger_lockout"):
            for region in self._regions:
                blockers |= region
        return blockers


class PositionHistory:
    """The last few agent cells, so a violation can revert more than one step.

    ``backtrack_steps=1`` reverts to the pre-move cell, which on a one-cell-move
    grid is the same outcome as refusing the move. Values above 1 are a genuine
    setback, and are the interesting sweep.
    """

    def __init__(self, backtrack_steps: int) -> None:
        # +1 so that revert(k) can reach k moves back from the current cell.
        self._q: deque[np.ndarray] = deque(maxlen=max(backtrack_steps, 1) + 1)

    def reset(self, cell) -> None:
        self._q.clear()
        self._q.append(np.asarray(cell, dtype=np.int64).copy())

    def push(self, cell) -> None:
        self._q.append(np.asarray(cell, dtype=np.int64).copy())

    def revert(self, steps: int) -> np.ndarray:
        """The cell `steps` moves before the current one, clamped to the oldest."""
        return self._q[max(0, len(self._q) - 1 - steps)].copy()
