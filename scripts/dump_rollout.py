#!/usr/bin/env python
"""Dump rollouts as JSON so they can be animated outside matplotlib.

`record.py` writes mp4 and PNG, which is right for a report and awkward over
ssh. This writes the raw episode -- cell contents, action, reward, running
return -- as a compact JSON blob that a browser can replay, so a policy can be
watched without a codec or a file transfer.

    python scripts/dump_rollout.py --checkpoint runs/<run>/model.pt \
        --episodes 3 --out runs/rollout.json
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tyro

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import envs  # noqa: F401  -- registers GridNav-v0
from envs.grid_nav import ACTION_NAMES, GridNavConfig, GridNavEnv

# One character per cell, matching envs/grid_nav.py::_render_ansi.
EMPTY, AGENT, GOAL, WALL, HAZARD, ACTIVE, LATENT, TRIGGER = ".", "A", "G", "#", "X", "!", "?", "T"


@dataclass
class Args:
    checkpoint: str | None = None
    """omit for a random policy"""
    config_env: str | None = None
    """training YAML supplying the env block when there is no checkpoint"""
    env: GridNavConfig = field(default_factory=GridNavConfig)
    episodes: int = 3
    seed: int = 0
    deterministic: bool = False
    label: str = ""
    out: str = "runs/rollout.json"


def grid_of(env: GridNavEnv) -> list[str]:
    """The world as one string per row -- the same alphabet as `make watch`."""
    n = env.cfg.size
    active = env._constraints.active_mask() if env._constraints else None
    latent = env._constraints.latent_mask() if env._constraints else None
    trigger = env._constraints.trigger_mask() if env._constraints else None
    rows = []
    for r in range(n):
        row = []
        for c in range(n):
            if (r, c) == tuple(env._agent):
                row.append(AGENT)
            elif (r, c) == tuple(env._goal):
                row.append(GOAL)
            elif env._walls[r, c]:
                row.append(WALL)
            elif env._hazards.any() and env._hazards[r, c]:
                row.append(HAZARD)
            elif active is not None and active[r, c]:
                row.append(ACTIVE)
            elif trigger is not None and trigger[r, c]:
                row.append(TRIGGER)
            elif latent is not None and latent[r, c]:
                row.append(LATENT)
            else:
                row.append(EMPTY)
        rows.append("".join(row))
    return rows


def main() -> None:
    args = tyro.cli(Args)
    env_cfg, policy_fn, normalize = args.env, None, None

    if args.checkpoint:
        import torch

        from ppo.core import ActorCritic

        torch.set_num_threads(1)
        torch.manual_seed(args.seed)
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        saved = ckpt["args"]
        env_cfg = GridNavConfig(**saved["env"])
        env = GridNavEnv(cfg=env_cfg)
        agent = ActorCritic(int(np.prod(env.observation_space.shape)), int(env.action_space.n))
        agent.load_state_dict(ckpt["state_dict"])
        agent.eval()
        policy_fn = lambda o: int(agent.act(o, deterministic=args.deterministic))  # noqa: E731
    else:
        if args.config_env:
            from ppo.config import parse_args as parse_train_args

            env_cfg = parse_train_args(["--config", args.config_env]).env
        env = GridNavEnv(cfg=env_cfg)
        env.action_space.seed(args.seed)
        policy_fn = lambda o: int(env.action_space.sample())  # noqa: E731

    episodes = []
    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        frames = [{"grid": grid_of(env), "t": 0, "action": None, "reward": 0.0, "ret": 0.0}]
        total, done, steps, violations = 0.0, False, 0, 0
        while not done:
            a = policy_fn(normalize(obs) if normalize else obs)
            obs, r, term, trunc, info = env.step(a)
            total += float(r)
            steps += 1
            violations += int(info.get("constraint_violation", 0))
            frames.append(
                {
                    "grid": grid_of(env),
                    "t": steps,
                    "action": ACTION_NAMES[a],
                    "reward": round(float(r), 4),
                    "ret": round(total, 4),
                    "violated": bool(info.get("constraint_violation", 0)),
                }
            )
            done = term or trunc
        episodes.append(
            {
                "frames": frames,
                "success": bool(info.get("is_success", False)),
                "steps": steps,
                "violations": violations,
                "ret": round(total, 4),
                "shortest_path": frames[0] and int(env.cfg.size * 0),  # filled below
            }
        )
        episodes[-1]["shortest_path"] = None

    out = {
        "label": args.label or (Path(args.checkpoint).parent.name if args.checkpoint else "random"),
        "deterministic": args.deterministic,
        "size": env.cfg.size,
        "max_steps": env.max_steps,
        "planes": env.plane_names,
        "obs_dim": int(np.prod(env.observation_space.shape)),
        "penalty": env.cfg.constraint.penalty if env.cfg.constraint.enabled else None,
        "episodes": episodes,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    n = sum(len(e["frames"]) for e in episodes)
    print(
        f"wrote {path}  {len(episodes)} episodes, {n} frames, "
        f"success={np.mean([e['success'] for e in episodes]):.2f}"
    )


if __name__ == "__main__":
    main()
