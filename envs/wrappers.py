"""Extra wrappers.

`EpisodeCostWrapper` exists for the Tuesday hazard phase. `RecordEpisodeStatistics`
tracks reward only, but a constrained-RL setup needs the cost signal accumulated
and reported *separately* from reward -- that separation is the whole point of
the constrained formulation (maximise return subject to E[cost] <= d, rather
than folding the constraint into the reward with a hand-tuned penalty).

`CountBonusWrapper` is the exploration side of the same problem, and
`CurriculumWrapper` the task-distribution side. All three are off unless a config
asks for them, and "off" means the wrapper is never constructed -- not that it
adds zero. That distinction is what keeps the golden transition-stream hash
intact.
"""

from __future__ import annotations

import math
from collections import deque

import gymnasium as gym


class EpisodeCostWrapper(gym.Wrapper):
    """Accumulate ``info["cost"]`` over an episode and emit it at episode end.

    Adds ``info["episode_cost"]`` on the terminating/truncating step. Pairs with
    a Lagrangian PPO variant later; for now it just gives `eval.py` and the
    ``--metric cost`` figure something to read.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._cost = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._cost = 0.0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._cost += float(info.get("cost", 0.0))
        if terminated or truncated:
            info["episode_cost"] = self._cost
            self._cost = 0.0
        return obs, reward, terminated, truncated, info


class CountTable:
    """A visit count per state, plus the step counter that anneals the bonus.

    Deliberately a separate object from the wrapper, so that N parallel sub-envs
    can be handed the SAME one. That is not a micro-optimisation: `CLAUDE.md`
    records per-sub-env statistics costing Pendulum -920 against -213, and
    `ppo/utils.py::share_obs_rms` exists for exactly this reason on the
    observation side. Eight sub-envs with eight private count tables would each
    see an eighth of the data and each believe every state is eight times
    rarer than it is -- the bonus would be ~2.8x too large and, worse, would
    disagree between sub-envs about which states are novel.
    """

    def __init__(self, beta: float, total_steps: int, anneal_frac: float = 1.0):
        self.beta = float(beta)
        self.total_steps = int(total_steps)
        self.anneal_frac = float(anneal_frac)
        self.counts: dict = {}
        self.steps = 0

    def current_beta(self) -> float:
        """beta annealed LINEARLY to 0, and 0 thereafter.

        The bonus is a bias on the objective: an agent maximising r + beta/sqrt(N)
        is not maximising r. Annealing to zero is what makes the FINAL objective
        the true one (Bellemare et al. 2016), so the number the run is judged on
        is the number the agent was last optimising.
        """
        horizon = max(1.0, self.total_steps * self.anneal_frac)
        return self.beta * max(0.0, 1.0 - self.steps / horizon)

    def visit(self, key) -> float:
        """Record a visit to `key` and return the bonus for having entered it."""
        self.steps += 1
        n = self.counts.get(key, 0) + 1
        self.counts[key] = n
        beta = self.current_beta()
        return beta / math.sqrt(n) if beta > 0.0 else 0.0


class CountBonusWrapper(gym.Wrapper):
    """``r += beta / sqrt(N(s))`` -- tabular count-based exploration.

    Aimed at one measured failure: `ppo_c_static_p5` reaches 0.131 success with
    `penalty: -5.0`, and the diagnosis in `RESULTS_CONSTRAINTS.md` section 2.1 is
    that a penalty five times the goal reward makes STANDING STILL locally
    optimal -- the agent avoids the region by not moving. That is an exploration
    failure (Go-Explore's "detachment"), not a credit-assignment one, and a
    novelty bonus is the direct answer to it. Tang et al. (2017) report exactly
    this recipe as strongest and cheapest on gridworlds, where the state space is
    small enough that a literal table is the right density model -- 64 cells on
    8x8, so the counts will never saturate the way they would on pixels.

    Two things worth knowing before reading a training curve from a run with
    this on:

    * The counts are GLOBAL over training, not per episode. Novelty means "this
      agent has rarely been here", which is a statement about the whole run.
    * `charts/episodic_return` therefore includes the bonus, because
      `RecordEpisodeStatistics` sits outside this wrapper. It converges to the
      true return as beta anneals to 0, and `scripts/eval.py` never builds this
      wrapper at all, so every reported evaluation number is bonus-free.

    The state key is the agent's cell when the env exposes one (GridNav), and the
    observation bytes otherwise -- which for a one-hot observation is the same
    partition, just slower.
    """

    def __init__(self, env: gym.Env, table: CountTable):
        super().__init__(env)
        self.table = table

    def _key(self, obs):
        cell = getattr(self.env.unwrapped, "_agent", None)
        if cell is None:
            return obs.tobytes()
        return (int(cell[0]), int(cell[1]))

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        bonus = self.table.visit(self._key(obs))
        # Reported so a run can be read back without the bonus, and so the
        # anneal is visible rather than inferred.
        info["count_bonus"] = bonus
        return obs, float(reward) + bonus, terminated, truncated, info


CURRICULUM_KNOBS = ("penalty", "n_regions", "region_size")


def build_ladder(knob: str, start: float, target: float, rungs: int) -> list:
    """The difficulty rungs from `start` (easy) up to `target` (the real task).

    `penalty` is interpolated GEOMETRICALLY because it spans 20x across the sweep
    (-0.25 to -5.0) and a linear ramp would spend two of three rungs in the
    already-easy half. The integer knobs are linear and rounded -- there are only
    ever two or three distinct values available to them anyway.

    Always ends exactly on `target`: the last rung IS the task the run will be
    evaluated on, and an off-by-one there would be invisible.
    """
    if knob not in CURRICULUM_KNOBS:
        raise ValueError(f"curriculum knob must be one of {CURRICULUM_KNOBS}, got {knob!r}")
    if rungs < 2:
        raise ValueError(f"curriculum rungs must be >= 2, got {rungs}")
    if knob == "penalty":
        # Both are <= 0 by convention; work in magnitudes and restore the sign.
        lo, hi = abs(float(start)), abs(float(target))
        if lo <= 0.0 or hi <= 0.0:
            raise ValueError(
                f"a penalty curriculum needs non-zero start and target, got {start} -> {target}"
            )
        ratio = (hi / lo) ** (1.0 / (rungs - 1))
        ladder = [-lo * ratio**i for i in range(rungs)]
        ladder[-1] = -hi  # exactly, not to within floating point
        return ladder
    lo, hi = int(round(float(start))), int(target)
    step = (hi - lo) / (rungs - 1)
    ladder = [int(round(lo + step * i)) for i in range(rungs)]
    ladder[-1] = hi
    # Collapse duplicates: `region_size 1 -> 2` over 3 rungs rounds to [1, 2, 2],
    # and a rung identical to the one below it costs a whole success window to
    # climb while changing nothing about the task.
    return list(dict.fromkeys(ladder))


class CurriculumState:
    """Shared difficulty level plus the running success window that moves it.

    ADR-style (OpenAI et al. 2019): promote when the recent success rate clears a
    high-water mark, demote when it falls below a low one. Both directions,
    because a promotion that turns out to be too hard should be undone rather
    than stalling the run at a difficulty the agent cannot learn from.

    Separate from the wrapper for the same reason `CountTable` is: N parallel
    sub-envs must share ONE of these. See `ppo/utils.py::share_curriculum`.
    """

    def __init__(
        self,
        ladder: list,
        window: int = 200,
        up: float = 0.7,
        down: float = 0.3,
        total_steps: int = 0,
        patience_frac: float = 0.0,
    ):
        if not 0.0 <= down < up <= 1.0:
            raise ValueError(f"need 0 <= down < up <= 1, got down={down} up={up}")
        self.ladder = list(ladder)
        self.window = int(window)
        self.up = float(up)
        self.down = float(down)
        self.total_steps = int(total_steps)
        self.patience_frac = float(patience_frac)
        self.level = 0
        self.episodes = 0
        self.steps = 0
        self._steps_at_level = 0
        self._recent: deque[bool] = deque(maxlen=self.window)

    @property
    def value(self):
        """The knob value at the current rung."""
        return self.ladder[self.level]

    @property
    def at_target(self) -> bool:
        return self.level == len(self.ladder) - 1

    @property
    def patience_steps(self) -> int:
        """Env steps after which a rung is left behind whether or not it was
        mastered. 0 disables the backstop."""
        return int(self.total_steps * self.patience_frac)

    def _move(self, delta: int) -> None:
        self.level += delta
        self._steps_at_level = 0
        # The window is CLEARED on every move. Without that, a single strong
        # window would promote on one episode and then keep promoting on the
        # next, taking several rungs on evidence gathered at the bottom one.
        self._recent.clear()

    def tick(self) -> None:
        """One env step. Drives the patience backstop, which is why it exists.

        MEASURED REASON. Promotion on success alone is not enough: at
        `penalty: -1.0` the week-2 runs peak at a 200-episode success rate of
        0.42-0.46 and NEVER reach 0.70, so a purely success-gated ramp on
        `cu_static_p5` would stall on its middle rung and the run would then be
        EVALUATED at -5.0 having never trained there. That is a broken
        experiment rather than a null result, so a rung is also left behind once
        `patience_frac` of the total budget has been spent on it. With 3 rungs
        and 0.25 that puts the agent on the target task by halfway through
        training at the latest, with half the run left to adapt.

        Success still promotes EARLY when the agent is doing well -- which is the
        part of the idea worth testing. Patience is only the floor.
        """
        self.steps += 1
        self._steps_at_level += 1
        limit = self.patience_steps
        if limit and self._steps_at_level >= limit and self.level < len(self.ladder) - 1:
            self._move(+1)

    def record(self, success: bool) -> None:
        """Log one finished episode and move the level if the window says so."""
        self.episodes += 1
        self._recent.append(bool(success))
        if len(self._recent) < self.window:
            return
        rate = sum(self._recent) / len(self._recent)
        if rate >= self.up and self.level < len(self.ladder) - 1:
            self._move(+1)
        elif rate <= self.down and self.level > 0:
            self._move(-1)


class CurriculumWrapper(gym.Wrapper):
    """Ramp one constraint knob up as the agent succeeds. GridNav only.

    Aimed at the measured shape of the static family's failure. `static_p025`
    (penalty -0.25) reaches 0.993 success on the SAME layout distribution with
    the SAME full-grid observation, while `static_p5` (penalty -5.0) reaches
    0.126 -- so a policy that solves this navigation exists inside this
    representation class, and what fails is finding it when the penalty is harsh
    from step 0. Learning the navigation first and the avoidance second is the
    whole idea (Narvekar et al. 2020 for the taxonomy; the ramp itself is ADR).

    Two properties worth stating because both are load-bearing:

    * **The config declares the TARGET, and the ramp climbs toward it.** The
      difficulty is applied by mutating the live env config, but `make_env`
      passes `asdict(args.env)` to `gym.make` and `save_checkpoint` stores
      `asdict(args)` -- so the CHECKPOINT records what the config declared, and
      `scripts/eval.py` rebuilds the env from that. Declaring the easy start
      would mean every curriculum run was silently evaluated on the easy task,
      with no error and a flattering number. Declaring the target removes that
      failure mode structurally instead of by remembering a flag.
    * **The level is applied at reset() only.** Changing the difficulty
      mid-episode changes the MDP under the agent, so the GAE bootstrap at the
      end of a rollout would describe a different task from the transitions that
      produced it.
    """

    def __init__(self, env: gym.Env, state: CurriculumState, knob: str):
        super().__init__(env)
        self.state = state
        self.knob = knob

    def _apply(self) -> None:
        # ConstraintEngine holds the SAME ConstraintConfig object the env reads
        # (envs/constraints.py, `self.cfg = cfg`), so one assignment reaches
        # both: GridNavEnv.step reads cfg.constraint.penalty live, and
        # ConstraintEngine.reset re-reads n_regions / region_size each episode.
        setattr(self.env.unwrapped.cfg.constraint, self.knob, self.state.value)

    def reset(self, **kwargs):
        self._apply()
        obs, info = self.env.reset(**kwargs)
        info["curriculum_level"] = self.state.level
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.state.tick()
        if terminated or truncated:
            self.state.record(bool(info.get("is_success", False)))
        info["curriculum_level"] = self.state.level
        return obs, reward, terminated, truncated, info
