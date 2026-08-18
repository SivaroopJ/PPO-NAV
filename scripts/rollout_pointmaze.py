#!/usr/bin/env python
"""Dump PointMaze rollouts as JSON so the agent's MOTION can be looked at.

Why this exists
---------------
Scalar charts hide the pathologies that matter in a continuous navigation task.
On the discrete side the ascii rollout is what revealed that 100% of greedy
GridNav failures were livelocks averaging 39.2 of 48 steps in one cell, and that
82.6% of them walked into WALLS rather than into forbidden cells -- neither fact
was visible in success rate, return, or explained_variance. The continuous
analogues (orbiting the goal without entering it, sliding along a boundary,
oscillating against a wall) are just as invisible and just as decisive.

`RESULTS_POINTMAZE.md` section 4 is the cautionary case: under DENSE reward both our
agent and the SB3 oracle learned to loiter beside the goal rather than enter it,
because entering ends the episode and forfeits the remaining reward. That is
instantly obvious in a trajectory plot and essentially invisible in a return curve.

    python scripts/rollout_pointmaze.py --checkpoint runs/.../model.pt --episodes 20
    python scripts/rollout_pointmaze.py --policy random --config configs/pointmaze_sparse.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

import gymnasium_robotics  # noqa: F401  (registers PointMaze)
import envs  # noqa: F401
from envs.adapters import adapt_observations
from ppo.config import parse_args as parse_train_args


class _ObsNormalizer:
    """The checkpoint's FROZEN observation statistics, replayed.

    Same contract as scripts/eval.py: evaluation must apply the transform
    training applied, and must not keep updating it. Without this the policy is
    fed inputs it never saw -- the failure that made the SB3 oracle score -1300
    instead of -160 and turned it into a worse-than-useless oracle.
    """

    def __init__(self, rms: dict, epsilon: float = 1e-8):
        self.mean = np.asarray(rms["mean"], dtype=np.float64)
        self.var = np.asarray(rms["var"], dtype=np.float64)
        self.epsilon = epsilon

    def __call__(self, obs):
        z = (np.asarray(obs, np.float64) - self.mean) / np.sqrt(self.var + self.epsilon)
        return np.clip(z, -10.0, 10.0).astype(np.float32)


def _maze_geometry(env) -> dict:
    """Wall rectangles and the cell size, in the same xy frame as the agent."""
    u = env.unwrapped
    maze = u.maze
    grid = np.array(maze.maze_map)
    s = maze.maze_size_scaling
    walls = []
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            if grid[r, c] == 1:
                x, y = maze.cell_rowcol_to_xy(np.array([r, c]))
                walls.append([float(x - s / 2), float(y - s / 2), float(s), float(s)])
    xs, ys = [], []
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            x, y = maze.cell_rowcol_to_xy(np.array([r, c]))
            xs.append(float(x)); ys.append(float(y))
    return {
        "walls": walls,
        "cell": float(s),
        "bounds": [min(xs) - s / 2, min(ys) - s / 2, max(xs) + s / 2, max(ys) + s / 2],
        "rows": int(grid.shape[0]),
        "cols": int(grid.shape[1]),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="")
    p.add_argument("--config", default="configs/pointmaze_sparse.yaml")
    p.add_argument("--policy", default="checkpoint", choices=["checkpoint", "random"])
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--label", default="")
    a = p.parse_args()

    import torch

    torch.manual_seed(a.seed)

    if a.policy == "checkpoint":
        from ppo.core import ActorCritic

        ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        saved = ckpt["args"]
        env_id = saved["env_id"]
        env_kwargs = saved.get("env_kwargs", {}) or {}
        env = adapt_observations(gym.make(env_id, **env_kwargs))
        agent = ActorCritic(
            int(np.prod(env.observation_space.shape)),
            int(env.action_space.shape[0]),
            continuous=True,
        )
        agent.load_state_dict(ckpt["state_dict"])
        agent.eval()
        rms = ckpt.get("obs_rms")
        if isinstance(rms, list):
            rms = rms[0] if rms else None
        norm = _ObsNormalizer(rms) if rms else (lambda o: np.asarray(o, np.float32))
    else:
        targs = parse_train_args(["--config", a.config])
        env_id = targs.env_id
        env_kwargs = targs.env_kwargs or {}
        env = adapt_observations(gym.make(env_id, **env_kwargs))
        agent = None
        norm = lambda o: np.asarray(o, np.float32)  # noqa: E731

    geom = _maze_geometry(env)
    # Forbidden regions come from the CHECKPOINT, not from a hardcoded literal,
    # so the picture can never disagree with the task the policy was trained on.
    geom["forbidden"] = []
    if a.policy == "checkpoint" and saved.get("cconstraint"):
        from envs.continuous_constraints import (
            ContinuousConstraintConfig,
            resolve_boxes,
        )

        ccfg = ContinuousConstraintConfig(**saved["cconstraint"])
        if ccfg.kind != "none":
            geom["forbidden"] = [
                [float(v) for v in b] for b in resolve_boxes(ccfg, env.unwrapped.maze)
            ]
    rng = np.random.default_rng(a.seed)
    episodes = []
    for _ in range(a.episodes):
        obs, info = env.reset(seed=int(rng.integers(1 << 30)))
        u = env.unwrapped
        goal = [float(v) for v in u.goal]
        xy, rewards = [], []
        term = trunc = False
        while not (term or trunc):
            pos = u.data.qpos[:2]
            xy.append([float(pos[0]), float(pos[1])])
            if agent is None:
                act = env.action_space.sample()
            else:
                with torch.no_grad():
                    t = torch.as_tensor(norm(obs), dtype=torch.float32).unsqueeze(0)
                    if a.deterministic:
                        act = agent.actor(t).squeeze(0).numpy()  # the Normal mean == deterministic action
                    else:
                        act, _, _, _ = agent.get_action_and_value(t)
                        act = act.squeeze(0).numpy()
                # NEVER store the clipped action for a training buffer -- here we
                # only store POSITIONS, so clipping for the env is harmless.
                act = np.clip(act, env.action_space.low, env.action_space.high)
            obs, r, term, trunc, info = env.step(act)
            rewards.append(float(r))
        pos = u.data.qpos[:2]
        xy.append([float(pos[0]), float(pos[1])])
        episodes.append({
            "xy": xy, "goal": goal, "success": bool(term),
            "steps": len(rewards), "return": float(sum(rewards)),
        })
    env.close()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "env_id": env_id, "label": a.label or a.policy, "geometry": geom,
        "deterministic": bool(a.deterministic), "episodes": episodes,
    }))
    ok = sum(e["success"] for e in episodes)
    print(f"{a.label or a.policy}: {ok}/{len(episodes)} success, "
          f"mean steps {np.mean([e['steps'] for e in episodes]):.0f} -> {out}")


if __name__ == "__main__":
    main()
