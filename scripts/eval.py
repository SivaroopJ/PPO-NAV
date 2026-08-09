"""Evaluate a policy. GIVEN — you do not need to edit this.

One script covers the random baseline, your trained checkpoint and an SB3
checkpoint, deliberately: the three numbers are only comparable if they come
from identical measurement code. A separate `random_baseline.py` would drift
within a day.

    python scripts/eval.py --policy random --env-id GridNav-v0 --episodes 2000 \
                           --out-json runs/random_baseline.json
    python scripts/eval.py --policy checkpoint --checkpoint runs/<run>/model.pt --deterministic
    python scripts/eval.py --policy sb3 --checkpoint runs/sb3__GridNav-v0__1/model.zip

Uses a single (non-vectorised) env: evaluation is cheap, and it keeps every
autoreset subtlety out of the reported numbers.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import gymnasium as gym
import numpy as np
import tyro

import envs  # noqa: F401  -- registers GridNav-v0
from envs.adapters import adapt_observations
from envs.grid_nav import GridNavConfig


@dataclass
class EvalArgs:
    policy: Literal["checkpoint", "random", "sb3"] = "checkpoint"
    checkpoint: str | None = None
    env_id: str = "GridNav-v0"
    env: GridNavConfig = field(default_factory=GridNavConfig)
    episodes: int = 500
    seed: int = 0
    deterministic: bool = False
    """argmax instead of sampling. Use for the headline number and for video."""
    out_json: str | None = None
    torch_threads: int = 2
    quiet: bool = False


def _build_env(args: EvalArgs, env_cfg: dict) -> gym.Env:
    kwargs = env_cfg if args.env_id.startswith("GridNav") else {}
    return adapt_observations(gym.make(args.env_id, **kwargs))


def evaluate(args: EvalArgs) -> dict:
    import torch

    torch.set_num_threads(args.torch_threads)

    env_cfg = asdict(args.env)
    policy_fn = None

    if args.policy == "checkpoint":
        if not args.checkpoint:
            raise SystemExit("--checkpoint is required for --policy checkpoint")
        from ppo.core import ActorCritic

        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        saved = ckpt["args"]
        # Evaluate on what it was TRAINED on unless explicitly overridden --
        # silently evaluating a 5x5 policy on 8x8 would be a plausible-looking lie.
        if saved.get("env_id", "").startswith("GridNav"):
            env_cfg = {**saved.get("env", {}), **_explicit_env_overrides()}
        args.env_id = saved.get("env_id", args.env_id)
        env = _build_env(args, env_cfg)
        agent = ActorCritic(int(np.prod(env.observation_space.shape)), int(env.action_space.n))
        agent.load_state_dict(ckpt["state_dict"])
        agent.eval()
        policy_fn = lambda obs: int(agent.act(obs, deterministic=args.deterministic))  # noqa: E731

    elif args.policy == "sb3":
        if not args.checkpoint:
            raise SystemExit("--checkpoint is required for --policy sb3")
        from stable_baselines3 import PPO

        env = _build_env(args, env_cfg)
        model = PPO.load(args.checkpoint, device="cpu")
        policy_fn = lambda obs: int(  # noqa: E731
            model.predict(obs, deterministic=args.deterministic)[0]
        )

    else:  # random
        env = _build_env(args, env_cfg)
        env.action_space.seed(args.seed)
        policy_fn = lambda obs: env.action_space.sample()  # noqa: E731

    returns, lengths, successes, costs, optimal = [], [], [], [], []
    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        # Shortest-path return is computable in closed form from the initial
        # Manhattan distance -- that is the ceiling this policy is measured against.
        d0 = info.get("manhattan")
        total, cost, steps, done = 0.0, 0.0, 0, False
        while not done:
            obs, reward, terminated, truncated, info = env.step(policy_fn(obs))
            total += float(reward)
            cost += float(info.get("cost", 0.0))
            steps += 1
            done = terminated or truncated
        returns.append(total)
        lengths.append(steps)
        successes.append(bool(info.get("is_success", False)))
        costs.append(cost)
        if d0 is not None:
            cfg = env.unwrapped.cfg
            optimal.append(cfg.goal_reward + cfg.step_penalty * d0)

    n = len(returns)
    out = {
        "policy": args.policy,
        "checkpoint": args.checkpoint,
        "env_id": args.env_id,
        "env": env_cfg,
        "episodes": n,
        "seed": args.seed,
        "deterministic": args.deterministic,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "sem_return": float(np.std(returns) / np.sqrt(n)),
        "mean_length": float(np.mean(lengths)),
        "success_rate": float(np.mean(successes)),
        "mean_cost": float(np.mean(costs)),
    }
    if optimal:
        out["oracle_mean_return"] = float(np.mean(optimal))
        out["optimality_ratio"] = out["mean_return"] / out["oracle_mean_return"]

    env.close()
    return out


def _explicit_env_overrides() -> dict:
    """Only env fields the user actually typed on the CLI override the
    checkpoint's stored config (that IS the generalization experiment)."""
    import sys

    typed = {}
    for i, tok in enumerate(sys.argv):
        if tok.startswith("--env."):
            key = tok[len("--env.") :].replace("-", "_").split("=")[0]
            raw = tok.split("=", 1)[1] if "=" in tok else sys.argv[i + 1]
            try:
                typed[key] = int(raw)
            except ValueError:
                try:
                    typed[key] = float(raw)
                except ValueError:
                    typed[key] = raw
    return typed


def main() -> None:
    args = tyro.cli(EvalArgs)
    result = evaluate(args)
    if not args.quiet:
        oracle = (
            f"  optimality={result['optimality_ratio']:.3f}"
            if "optimality_ratio" in result
            else ""
        )
        print(
            f"{result['policy']:<10} {result['env_id']}  n={result['episodes']}\n"
            f"  return={result['mean_return']:.4f} +/- {result['std_return']:.4f} "
            f"(sem {result['sem_return']:.4f})\n"
            f"  success={result['success_rate']:.3f}  length={result['mean_length']:.2f}  "
            f"cost={result['mean_cost']:.3f}{oracle}"
        )
    if args.out_json:
        path = Path(args.out_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2))
        print(f"  -> {path}")


if __name__ == "__main__":
    main()
