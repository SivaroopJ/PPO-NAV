"""Hyperparameters and config loading. GIVEN — you do not need to edit this.

Layering: the tyro dataclass is the schema, YAML supplies defaults, the CLI
overrides YAML.

    python -m ppo.train --config configs/gridnav_v0.yaml --seed 3 --env.size 8

Why both and not one:
* The dataclass must be the schema because cleanrl's `Args` is a tyro dataclass
  (ppo.py:17-78). Diverging to a dict-based config would break the line-by-line
  diffability the whole project strategy rests on. Free `--help` and type
  checking come along with it.
* YAML must exist because "3 seeds x 5 env variants" provenance cannot live in
  shell history. The fully resolved config is copied into every run directory,
  so `runs/*/config.yaml` is a self-describing experiment log.
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

import tyro
import yaml

from envs.continuous_constraints import ContinuousConstraintConfig
from envs.grid_nav import GridNavConfig
from envs.lidar import LidarConfig
from envs.wrappers import CURRICULUM_KNOBS


@dataclass
class CurriculumConfig:
    """Success-triggered difficulty ramp. ``knob=""`` disables it entirely.

    Nested on `Args`, so YAML says ``curriculum: {knob: penalty}`` and the CLI
    says ``--curriculum.knob penalty``; `_merge` already recurses into nested
    dataclasses and still raises on unknown keys.

    THE `env:` BLOCK DECLARES THE TARGET. `start` is the easy end and the ramp
    climbs toward whatever the config already asks for, so the checkpoint -- and
    therefore `scripts/eval.py` -- sees the hard task. See
    `envs/wrappers.py::CurriculumWrapper` for why that direction is the one that
    cannot silently mis-measure a run.
    """

    knob: str = ""  # "" = off; penalty | n_regions | region_size
    start: float = 0.0
    """The easy end of the ladder. Ignored when `knob` is empty."""
    rungs: int = 3
    """Difficulty levels, inclusive of `start` and the target."""
    window: int = 200
    """Episodes in the running success window that drives promotion."""
    up: float = 0.7
    """Promote when the window's success rate reaches this."""
    down: float = 0.15
    """Demote when it falls to this. Both directions, ADR-style: a promotion
    that turns out to be too hard should be undone rather than stalling the run
    at a difficulty it cannot learn from. Kept well below the rates these
    configs actually reach (0.32-0.46 at penalty -1.0) so demotion stays a
    safety valve rather than a routine event."""
    patience_frac: float = 0.25
    """Fraction of `total_timesteps` after which a rung is left behind whether
    or not it was mastered. 0.0 disables the backstop.

    Not optional in practice. At `penalty: -1.0` the week-2 runs peak at a
    200-episode success rate of 0.46 and NEVER reach `up`, so a purely
    success-gated ramp stalls mid-ladder -- and the run is then EVALUATED on the
    target it never trained on, which is a broken experiment rather than a
    null result. At 0.25 with 3 rungs the agent is on the target task by
    halfway through training at the latest."""

    @property
    def enabled(self) -> bool:
        return bool(self.knob)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Also called from `Args.finalize`, not only at construction.

        A field assigned after `__post_init__` -- which is how every programmatic
        caller and every test builds one -- would otherwise reach the wrapper
        unchecked and fail inside `SyncVectorEnv`'s constructor, where the
        traceback names gymnasium rather than the config.
        """
        if not self.enabled:
            return
        if self.knob not in CURRICULUM_KNOBS:
            raise ValueError(
                f"curriculum.knob must be one of {CURRICULUM_KNOBS} (or empty), "
                f"got {self.knob!r}"
            )
        if self.rungs < 2:
            raise ValueError(f"curriculum.rungs must be >= 2, got {self.rungs}")
        if not 0.0 <= self.down < self.up <= 1.0:
            raise ValueError(
                f"need 0 <= curriculum.down < curriculum.up <= 1, "
                f"got down={self.down} up={self.up}"
            )
        if self.window < 1:
            raise ValueError(f"curriculum.window must be >= 1, got {self.window}")
        if not 0.0 <= self.patience_frac <= 1.0:
            raise ValueError(
                f"curriculum.patience_frac must be in [0, 1], got {self.patience_frac}"
            )
        if self.patience_frac and self.patience_frac * (self.rungs - 1) > 1.0:
            raise ValueError(
                f"curriculum.patience_frac={self.patience_frac} x {self.rungs - 1} "
                f"promotions exceeds the whole run: the target rung would never "
                f"be reached, and the run would be evaluated on a task it never "
                f"trained on"
            )


@dataclass
class Args:
    """Mirrors cleanrl ppo.py:17-78 field for field, plus four additions marked NEW."""

    exp_name: str = "ppo"
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = False
    """if toggled, cuda will be used when available.

    NEW: defaults to False, not cleanrl's True. There is no usable GPU on this
    machine (Tesla K80 + driver CUDA 11.4 against a cu130 torch build), and a
    64x64 MLP is faster on CPU anyway."""
    capture_video: bool = False
    """whether to capture videos of the agent performances (see scripts/record.py)"""

    # Algorithm specific arguments
    env_id: str = "GridNav-v0"
    """the id of the environment"""
    total_timesteps: int = 500000
    """total timesteps of the experiments"""
    learning_rate: float = 2.5e-4
    """the learning rate of the optimizer"""
    num_envs: int = 8
    """the number of parallel game environments"""
    num_steps: int = 128
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 4
    """the number of mini-batches"""
    update_epochs: int = 4
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function"""
    ent_coef: float = 0.01
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float | None = None
    """the target KL divergence threshold"""

    # --- NEW: not in cleanrl -------------------------------------------------
    bootstrap_on_truncation: bool = True
    """DIVERGENCE FROM CLEANRL. cleanrl sets next_done = terminated OR truncated
    (ppo.py:206) and zeroes the GAE bootstrap on both, i.e. it treats a
    time-limit cutoff as if the world ended. That is survivable on CartPole and
    wrong on GridNav, where truncation is the COMMON episode ending. SB3
    bootstraps too, which is what makes it a fair oracle here.

    Set False only to reproduce cleanrl exactly when diffing."""
    torch_threads: int = 2
    """CPU threads. This is a shared 16-core machine; see the Makefile header."""
    save_model: bool = True
    """save runs/<run_name>/model.pt at the end"""
    init_from: str = ""
    """NEW (week 3). Path to a checkpoint whose weights INITIALISE the policy,
    instead of the orthogonal init. "" = off, and off means nothing is loaded and
    the run is byte-identical to before this field existed.

    This is the BC -> PPO handoff of week 3 Phase 3. It changes the STARTING
    POINT of optimisation and nothing else: no loss term, no advantage, no
    schedule, no update rule. `ppo/utils.py::load_init_checkpoint` performs the
    load and also restores the checkpoint's observation statistics, because on a
    `normalize_obs` env those statistics are part of the policy -- weights
    trained against one normalisation evaluated under another describe a
    different function, silently."""
    env: GridNavConfig = field(default_factory=GridNavConfig)
    """env kwargs, applied only when env_id starts with 'GridNav'. tyro exposes
    these as --env.size, --env.shaping, ..."""
    env_kwargs: dict[str, Any] = field(default_factory=dict)
    """NEW. gym.make kwargs for NON-GridNav envs, e.g. PointMaze's
    continuing_task. Kept separate from `env` because that one is a typed
    GridNavConfig and these are per-environment."""
    normalize_obs: bool = False
    """NEW. Running mean/std normalisation of observations, plus a clip to +-10.

    MUST stay False for GridNav: its observations are already one-hot in [0, 1],
    and turning this on would make every number in RESULTS.md irreproducible.
    Effectively MANDATORY for continuous control, where observations are
    unbounded physical quantities -- feeding those raw into tanh saturates the
    first layer and the network never learns. Detail #14 of the 37."""
    normalize_reward: bool = False
    """NEW. Running-std reward scaling, plus a clip to +-10. Detail #15.
    Separate flag from normalize_obs because it is far less often needed."""
    count_bonus: float = 0.0
    """NEW. beta for the count-based exploration bonus r += beta/sqrt(N(s)).
    0.0 = off, and off means the wrapper is never constructed, so the transition
    stream is untouched. See envs/wrappers.py::CountBonusWrapper -- it targets
    the one failure (`static_p5`) that is exploration-limited rather than
    representation-limited."""
    count_bonus_anneal_frac: float = 1.0
    """NEW. Fraction of `total_timesteps` over which beta decays linearly to 0.
    1.0 anneals across the whole run. The anneal is not optional in spirit: the
    bonus biases the objective, and only beta -> 0 makes the FINAL objective the
    true one (Bellemare et al. 2016)."""
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    cconstraint: ContinuousConstraintConfig = field(
        default_factory=ContinuousConstraintConfig
    )
    """Soft constraints for CONTINUOUS envs (PointMaze). Deliberately separate
    from `env.constraint`, which is GridNav's and is nested inside `GridNavConfig`
    because it is part of that env's own config object. This one is a wrapper
    applied by `make_env`, so it belongs on `Args`."""
    lidar: LidarConfig = field(default_factory=LidarConfig)
    """Wall-ranging observation for CONTINUOUS envs -- the Track B channel. OFF by
    default, and off means the wrapper is never constructed, so every run predating it
    is byte-identical. Turning it ON WIDENS THE OBSERVATION from 8 to 8 + n_rays, which
    makes checkpoints mutually unloadable across the boundary; that refusal is the
    intended guard, not a nuisance. See envs/lidar.py."""
    """NEW. Success-triggered difficulty ramp; `curriculum.knob` empty = off, and
    off means the wrapper is never constructed. tyro exposes these as
    --curriculum.knob, --curriculum.start, ..."""

    # --- filled in at runtime ------------------------------------------------
    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0

    def finalize(self) -> "Args":
        """cleanrl ppo.py:130-132, plus the consistency checks cleanrl lacks."""
        self.batch_size = int(self.num_envs * self.num_steps)
        self.minibatch_size = int(self.batch_size // self.num_minibatches)
        self.num_iterations = self.total_timesteps // self.batch_size

        if self.batch_size % self.num_minibatches != 0:
            raise ValueError(
                f"batch_size {self.batch_size} is not divisible by num_minibatches "
                f"{self.num_minibatches}; the last minibatch would be short and "
                f"samples would be weighted unevenly"
            )
        if self.num_iterations < 1:
            raise ValueError(
                f"total_timesteps {self.total_timesteps} < batch_size {self.batch_size}: "
                f"there would be zero updates"
            )
        if self.env.shaping and self.env.shaping_gamma != self.gamma:
            raise ValueError(
                f"potential-based shaping is policy-invariant only when the shaping "
                f"discount equals the agent's: env.shaping_gamma={self.env.shaping_gamma} "
                f"!= gamma={self.gamma}. Fix one of them."
            )
        if self.count_bonus < 0.0:
            raise ValueError(f"count_bonus must be >= 0, got {self.count_bonus}")
        if not 0.0 < self.count_bonus_anneal_frac <= 1.0:
            raise ValueError(
                f"count_bonus_anneal_frac must be in (0, 1], got "
                f"{self.count_bonus_anneal_frac}"
            )
        if isinstance(self.curriculum, dict):  # YAML/CLI may hand back a plain dict
            self.curriculum = CurriculumConfig(**self.curriculum)
        self.curriculum.validate()
        self.cconstraint.validate()
        if isinstance(self.lidar, dict):  # a dict from YAML, as for `cconstraint`
            self.lidar = _merge(LidarConfig(), self.lidar)
        self.lidar.validate()
        if self.lidar.enabled and not self.env_id.startswith(("PointMaze", "AntMaze")):
            raise ValueError(
                f"lidar.enabled needs a maze geometry to range against; env_id "
                f"{self.env_id!r} has none"
            )
        if self.lidar.enabled and not self.normalize_obs:
            # The rays are already in [0, 1] but the 8-float prefix is not, and mixing
            # raw positions with normalised rays is the input-scale bug that cost this
            # project -160 -> -1300 once already.
            print("[ppo] NOTE: lidar.enabled with normalize_obs=false -- the ray channel "
                  "is in [0, 1] while position and velocity are not.")
        if (
            self.cconstraint.shape == "potential"
            and self.cconstraint.shaping_gamma != self.gamma
        ):
            raise ValueError(
                f"cconstraint.shape='potential' is policy-invariant only when the "
                f"shaping discount equals the agent's: "
                f"cconstraint.shaping_gamma={self.cconstraint.shaping_gamma} "
                f"!= gamma={self.gamma}. Fix one of them."
            )
        if self.cconstraint.goal_reward != 1.0 and "Dense" in self.env_id:
            raise ValueError(
                f"cconstraint.goal_reward scales the TASK reward, which is only "
                f"'the payout at the destination' on a SPARSE env. {self.env_id} is "
                f"dense, so it would scale the per-step reward everywhere instead. "
                f"Use the unsuffixed (sparse) id."
            )
        if self.curriculum.enabled and not self.env_id.startswith("GridNav"):
            raise ValueError(
                f"the curriculum ramps a GridNav constraint knob "
                f"({self.curriculum.knob}); env_id={self.env_id} has none"
            )
        if self.curriculum.enabled and not self.env.constraint.enabled:
            raise ValueError(
                "curriculum.knob is set but env.constraint.kind is 'none': there is "
                "no constraint to ramp"
            )
        return self

    @property
    def run_name(self) -> str:
        return f"{self.env_id}__{self.exp_name}__{self.seed}"


def _merge(obj: Any, raw: dict) -> Any:
    """Recursively overlay a dict onto a dataclass instance.

    Raises on unknown keys. This is deliberate: a typo'd `gae_lamda:` that is
    silently ignored is a two-hour debugging session, and the failure mode is
    "my hyperparameter had no effect", which looks exactly like an algorithm bug.
    """
    if not isinstance(raw, dict):
        raise TypeError(f"expected a mapping, got {type(raw).__name__}")
    valid = {f.name: f for f in dataclasses.fields(obj)}
    unknown = set(raw) - set(valid)
    if unknown:
        raise ValueError(
            f"unknown config key(s) {sorted(unknown)} for {type(obj).__name__}; "
            f"valid keys are {sorted(valid)}"
        )
    for key, value in raw.items():
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            setattr(obj, key, _merge(current, value))
        else:
            setattr(obj, key, value)
    return obj


def parse_args(argv: list[str] | None = None) -> Args:
    """--config points at a YAML; everything else is a tyro CLI override."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None)
    known, rest = pre.parse_known_args(argv)

    base = Args()
    if known.config:
        path = Path(known.config)
        if not path.exists():
            raise FileNotFoundError(f"config not found: {path}")
        base = _merge(base, yaml.safe_load(path.read_text()) or {})
        if not base.exp_name or base.exp_name == "ppo":
            base.exp_name = base.exp_name or path.stem

    return tyro.cli(Args, default=base, args=rest).finalize()


def coerce_env_kwargs(raw: dict) -> dict:
    """Turn CLI strings into real Python scalars.

    tyro types an untyped `dict` field's values as `str`, so
    `--env-kwargs continuing_task False` yields the STRING "False" -- which is
    truthy. Passed to gym.make, PointMaze's `if not self.continuing_task`
    silently takes the wrong branch and you evaluate a continuing task while
    believing it is episodic. That produced a random baseline with 25% success
    and a mean episode length of exactly 300.0, which is self-contradictory:
    an episode that reaches the goal must end before the limit.

    YAML configs are unaffected -- yaml.safe_load already gives real bools --
    so this is only needed on the CLI path.
    """
    out = {}
    for key, value in raw.items():
        if isinstance(value, str):
            low = value.strip().lower()
            if low in ("true", "false"):
                value = low == "true"
            elif low in ("none", "null"):
                value = None
            else:
                for cast in (int, float):
                    try:
                        value = cast(value)
                        break
                    except ValueError:
                        pass
        out[key] = value
    return out


def to_dict(args: Args) -> dict:
    return dataclasses.asdict(args)


def save_config(args: Args, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(to_dict(args), sort_keys=False))
