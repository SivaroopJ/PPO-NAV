"""Config for PPO + Sibling Rivalry. Extends `ppo.config.Args` by plain dataclass
inheritance, so every PPO hyperparameter keeps its exact meaning, `_merge`'s
unknown-key rejection keeps working, and `tyro` derives `--sr.epsilon` and friends
for free -- the same arrangement `ppo_lag/config.py` uses."""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import tyro
import yaml

from ppo.config import Args, _merge
from ppo_sr.rewards import REWARD_MODES, TERMINAL_MODES


@dataclass
class GeodesicConfig:
    """Settings for the shortest-path field behind `reward_mode: geodesic_progress`."""

    resolution: int = 200
    """Dijkstra grid points per axis. 200 over a ~12-unit map is ~6 cm."""
    ball_radius: float = 0.10
    """Hard minimum wall clearance. Non-zero on purpose: a gap the point mass cannot
    fit through is not a path, so this makes the result the BALL's geodesic."""
    precompute: bool = True
    """Warm-start one field per goal cell at construction. On the fixed-goal maps there
    is exactly one, so this costs ~0.2 s once; the jittered goals fill in lazily."""
    quantise: float = 0.05
    """World-unit grid the goal is snapped to before the Dijkstra cache lookup. The seed
    then sits within quantise/2 = 0.025 of the true goal.

    DO NOT raise this to the cell size. That was tried: the field's zero set becomes the
    delta-ball around the CELL CENTRE while success is the delta-ball around the JITTERED
    goal, the two are displaced by up to 0.33, and 5 of 13 failed episodes ended with
    d_geo == 0 exactly -- the reward scoring a perfect finish on an episode the
    environment scored a failure. See ppo_sr/rewards.py::GeodesicDistance."""
    max_fields: int = 256
    """Cache cap. The jitter is +-0.25 per axis, so at quantise 0.05 a single goal cell
    needs at most 11*11 = 121 fields (39 MB at resolution 200)."""

    def validate(self) -> None:
        if self.resolution < 32:
            raise ValueError(f"geodesic.resolution must be >= 32, got {self.resolution}")
        if self.ball_radius < 0:
            raise ValueError(f"geodesic.ball_radius must be >= 0, got {self.ball_radius}")
        if not 0 < self.quantise <= 0.25:
            raise ValueError(
                f"geodesic.quantise must be in (0, 0.25], got {self.quantise}. Above the "
                "jitter scale the field's zero set separates from the true success set."
            )
        if self.max_fields < 1:
            raise ValueError(f"geodesic.max_fields must be >= 1, got {self.max_fields}")


@dataclass
class SRConfig:
    """The Sibling Rivalry block. Defaults follow Trott et al. (2019) where our
    environment permits; every departure is called out in the field docstring and in
    `docs/ppo_sr_implementation.md`."""

    reward_mode: str = "sr"
    """One of `ppo_sr.rewards.REWARD_MODES`. This field IS the experiment: the four
    arms differ in nothing else."""

    delta: float = 0.45
    """Success radius. The paper uses 0.15; we use PointMaze's OWN threshold, which is
    hardcoded at 0.45 in `maze_v4.py` (`compute_terminated`: `norm <= 0.45`) with no
    kwarg to change it. Setting delta below 0.45 would create states that terminate the
    episode and log `is_success=1` while the reward pays them as a FAILURE -- the
    training signal and the reported metric would then disagree. `finalize` warns."""

    epsilon: float = 5.0
    """Inclusion threshold for the closer sibling (paper Algorithm 1): tau_c enters the
    buffer only if `d(s_T^c, s_T^f) < epsilon` or tau_c reached the goal. tau_f always
    enters.

    The paper's point-maze value is 5.0 on a 10x10 maze. DO NOT assume it transfers:
    epsilon is in world units and its whole job is to be comparable to the typical
    sibling separation rho on THIS map. Too large and tau_c is always accepted, which
    turns the filtering off and reduces SR to naive shaping plus a repulsion term; too
    small and only the worse sibling is ever trained on. Calibrate with
    `scripts/sr_calibrate.py`, record the measured rho percentiles in the config header,
    and watch `sr/accept_rate_c` -- pinned at 0.0 or 1.0 means the algorithm degenerated.
    Use `.inf` to always include tau_c (the paper's bit-flipping setting)."""

    use_anti_goal: bool = True
    """Give the critic V(s, g, gbar), per the paper. Meaningless without
    `reward_mode: sr`, so `finalize` rejects that combination. `False` with
    `reward_mode: sr` is a legitimate ablation ("does the conditioning matter?")."""

    log_pairs: bool = True
    """Write `sibling.csv`, one row PER PAIR (never per timestep -- CLAUDE.md records
    per-episode TensorBoard scalars costing 55% of wall clock on short episodes)."""

    geodesic: GeodesicConfig = field(default_factory=GeodesicConfig)

    @property
    def terminal_only(self) -> bool:
        return self.reward_mode in TERMINAL_MODES

    def validate(self) -> None:
        if self.reward_mode not in REWARD_MODES:
            raise ValueError(
                f"sr.reward_mode must be one of {REWARD_MODES}, got {self.reward_mode!r}"
            )
        if self.delta <= 0:
            raise ValueError(f"sr.delta must be > 0, got {self.delta}")
        if self.epsilon < 0:
            raise ValueError(f"sr.epsilon must be >= 0, got {self.epsilon}")
        if self.use_anti_goal and self.reward_mode != "sr":
            raise ValueError(
                f"sr.use_anti_goal=True with reward_mode={self.reward_mode!r}: nothing "
                "defines an anti-goal outside SR, so the critic would be conditioned on "
                "a quantity with no bearing on the return. Set use_anti_goal: false."
            )
        self.geodesic.validate()


@dataclass
class SRArgs(Args):
    """`Args` plus the `sr` block."""

    sr: SRConfig = field(default_factory=SRConfig)

    maze_bank: list[str] = field(default_factory=list)
    """Track B: names from `ppo_sr.test_mazes.MAZES` to train across simultaneously.
    Empty (the default) means the single layout in `env_kwargs.maze_map`, i.e. every
    Track A run is unaffected. Sub-env PAIRS are assigned round-robin over the bank, so
    sibling pairing survives -- see `ppo_sr/collect.py::make_sr_vector_env`."""

    maze: str = ""
    """Difficulty name from `ppo_sr.mazes.MAZES` (easy/medium/hard). Purely
    documentary -- the map itself travels in `env_kwargs.maze_map`, because that is
    what `gym.make` reads -- but it lands in `config.yaml` and in the checkpoint, so a
    run dir says which ladder rung it is without re-deriving it from the grid."""

    def finalize(self) -> "SRArgs":
        super().finalize()
        # A dict from YAML is not coerced by Args.finalize (it only knows `curriculum`).
        if isinstance(self.sr, dict):  # pragma: no cover - defensive, _merge builds the dataclass
            self.sr = _merge(SRConfig(), self.sr)
        self.sr.validate()

        # SR pairs sub-envs 2i / 2i+1. An odd count would silently drop the last one.
        if self.num_envs % 2 != 0 or self.num_envs < 2:
            raise ValueError(
                f"num_envs must be even and >= 2 for sibling pairing, got {self.num_envs}"
            )

        # Terminal-only reward means the terminal payout IS the return; bootstrapping
        # past it would double-count, and the paper's own table says "Bootstrap Value:
        # No". Required of EVERY arm, not just the terminal ones: `bootstrap_on_truncation`
        # is a PPO-side setting, PPO_SR.md section 7 requires the arms to share those,
        # and two of the four cannot have it on. Enforcing it here means the comparison
        # cannot silently drift.
        if self.bootstrap_on_truncation:
            raise ValueError(
                "ppo_sr requires bootstrap_on_truncation: false on every arm. The "
                "terminal-reward arms cannot bootstrap past their own payout (Trott et "
                "al. Table 1: 'Bootstrap Value: No'), and the arms must share their PPO "
                "settings, so the dense arms turn it off too."
            )

        if self.sr.reward_mode == "geodesic_progress" and not self.env_id.startswith(
            ("PointMaze", "AntMaze")
        ):
            raise ValueError(
                "reward_mode 'geodesic_progress' needs a maze geometry to plan over; "
                f"env_id {self.env_id!r} has none"
            )

        if self.maze_bank:
            from ppo_sr.test_mazes import MAZES as _BANK

            unknown = [m for m in self.maze_bank if m not in _BANK]
            if unknown:
                raise ValueError(f"maze_bank names not in the bank: {unknown}")
            # Fewer pairs than mazes means some bank entries are never visited, which
            # would make the training distribution silently narrower than the config says.
            if self.num_envs // 2 < len(self.maze_bank):
                raise ValueError(
                    f"maze_bank has {len(self.maze_bank)} mazes but num_envs="
                    f"{self.num_envs} gives only {self.num_envs // 2} sibling pairs; "
                    f"{len(self.maze_bank) - self.num_envs // 2} maze(s) would never be "
                    f"visited. Raise num_envs or shrink the bank."
                )

        if self.maze and self.maze not in ("easy", "medium", "hard"):
            raise ValueError(f"maze must be easy/medium/hard or empty, got {self.maze!r}")

        # Warnings, not errors: each is a legitimate but easily-unintended setting.
        if self.sr.delta < 0.45 and self.env_id.startswith("PointMaze"):
            print(
                f"[ppo_sr] NOTE: sr.delta={self.sr.delta} is below PointMaze's own "
                "hardcoded success radius 0.45, so some episodes will terminate as "
                "successes while the reward pays them as failures. Logged as "
                "sr/delta_disagreement_rate."
            )
        if self.sr.reward_mode == "sr" and not self.sr.use_anti_goal:
            print(
                "[ppo_sr] NOTE: SR reward with a goal-only critic (use_anti_goal=false). "
                "This is the conditioning ablation, not the paper's configuration."
            )
        return self

    @property
    def run_name(self) -> str:
        return f"{self.env_id}__{self.exp_name}__{self.seed}"


def parse_sr_args(argv: list[str] | None = None) -> SRArgs:
    """--config points at a YAML; everything else is a tyro CLI override.

    A copy of `ppo.config.parse_args` with `Args` -> `SRArgs`, reusing `_merge` so the
    unknown-key rejection and the nested-dataclass recursion stay in ONE place.
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None)
    known, rest = pre.parse_known_args(argv)

    base = SRArgs()
    if known.config:
        path = Path(known.config)
        if not path.exists():
            raise FileNotFoundError(f"config not found: {path}")
        base = _merge(base, yaml.safe_load(path.read_text()) or {})
        if not base.exp_name or base.exp_name == "ppo":
            base.exp_name = base.exp_name or path.stem

    return tyro.cli(SRArgs, default=base, args=rest).finalize()


def to_dict(args: SRArgs) -> dict:
    return dataclasses.asdict(args)
