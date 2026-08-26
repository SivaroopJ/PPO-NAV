"""Config for PPO-Lagrangian. Extends `ppo.config.Args` rather than replacing it,
so every PPO hyperparameter keeps its exact meaning and the two algorithms are
comparable field for field."""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import tyro
import yaml

from ppo.config import Args, _merge


@dataclass
class LagArgs(Args):
    """`Args` plus the Lagrangian block. Defaults reproduce the formulation in
    Ray, Achiam & Amodei (2019), "Benchmarking Safe Exploration in Deep RL"
    (`openai/safety-starter-agents`), which is the reference PPO-Lagrangian."""

    cost_limit: float = 1.0
    """Budget d: the target EPISODIC cost. lambda rises while measured cost
    exceeds it and falls below. Units are this project's `info["cost"]`, i.e.
    one per step spent inside a forbidden region."""
    lambda_lr: float = 0.035
    """Step size for the dual ascent on lambda."""
    lambda_init: float = 0.0
    """Starting multiplier. 0.0 means the first updates are pure PPO, so any
    early degradation is attributable to PPO rather than to the constraint term."""
    lambda_max: float = 100.0
    """Projection ceiling. Unbounded lambda can swamp the task advantage entirely
    and collapse the policy to 'never move'."""
    cost_gamma: float = 0.99
    """Discount for the COST return. Kept separate from `gamma` because the
    constraint horizon need not equal the task horizon."""
    cost_gae_lambda: float = 0.95
    cost_vf_coef: float = 0.5
    """Weight on the cost-critic loss."""
    normalize_lagrangian: bool = True
    """Divide the combined advantage by (1 + lambda). Standard in the reference:
    without it the effective policy learning rate grows with lambda and the run
    destabilises exactly when the constraint starts binding."""

    def finalize(self) -> "LagArgs":
        super().finalize()
        if self.cost_limit < 0:
            raise ValueError(f"cost_limit must be >= 0, got {self.cost_limit}")
        if self.lambda_lr < 0:
            raise ValueError(f"lambda_lr must be >= 0, got {self.lambda_lr}")
        if self.lambda_init < 0:
            raise ValueError(f"lambda_init must be >= 0, got {self.lambda_init}")
        if self.lambda_max <= 0:
            raise ValueError(f"lambda_max must be > 0, got {self.lambda_max}")
        return self


def parse_lag_args(argv: list[str] | None = None) -> LagArgs:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None)
    known, rest = pre.parse_known_args(argv)
    base = LagArgs()
    if known.config:
        path = Path(known.config)
        if not path.exists():
            raise FileNotFoundError(f"config not found: {path}")
        base = _merge(base, yaml.safe_load(path.read_text()) or {})
        if not base.exp_name or base.exp_name == "ppo":
            base.exp_name = base.exp_name or path.stem
    return tyro.cli(LagArgs, default=base, args=rest).finalize()


def to_dict(args: LagArgs) -> dict:
    return dataclasses.asdict(args)
