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

from envs.grid_nav import GridNavConfig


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
    reward_scale: float = 1.0
    """NEW. Multiplies the substituted reward (reward_mode != native).

    Only a diagnostic: a positive scalar cannot change the optimal policy, but it
    does change the return magnitude the critic must fit. See
    RESULTS_POINTMAZE_SPARSE.md section 3."""
    reward_mode: str = "native"
    """NEW. Replace the env's reward with one derived from the goal-reached flag.

    'native'     -- passthrough, the default; nothing changes.
    'goal_bonus' -- 1.0 on the goal step, 0.0 elsewhere; return IS the success rate.
    'step_cost'  -- 0.0 on the goal step, -1.0 elsewhere; return is minus the
                    time to the goal.

    Both non-native modes exist to remove PointMaze's loitering exploit
    (RESULTS_POINTMAZE.md section 4). See envs/wrappers.py::RewardModeWrapper."""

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

        from envs.wrappers import REWARD_MODES

        if self.reward_mode not in REWARD_MODES:
            raise ValueError(
                f"reward_mode must be one of {REWARD_MODES}, got {self.reward_mode!r}"
            )
        if self.reward_mode == "step_cost" and self.normalize_reward:
            raise ValueError(
                "reward_mode='step_cost' with normalize_reward=True: the reward is a "
                "constant -1 everywhere except the goal step, so a running-std "
                "normaliser divides by roughly zero. Reward normalisation already cost "
                "this project Pendulum -920 against -213 (RESULTS_POINTMAZE.md section "
                "2); do not repeat it. Set normalize_reward: false."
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
