#!/usr/bin/env python
"""Evaluate a checkpoint on a maze it was NOT trained on.

Week 3 sections 19-20 (generalisation splits) and question Q10. Deliberately a
separate script rather than a flag on `scripts/eval.py`, because that script
FORCES the checkpoint's own `env_id` on purpose -- "silently evaluating a 5x5
policy on 8x8 would be a plausible-looking lie" (its own comment). Cross-geometry
evaluation has to be an explicit act, and this script prints the train/test pair
on every line so a transfer number can never be mistaken for an in-distribution
one.

    python scripts/eval_transfer.py --checkpoint runs/bc__.../model.pt \
        --env-id PointMaze_Large-v3 --episodes 200

WHY THIS IS POSSIBLE AT ALL
Every PointMaze map flattens to the same 8-dim observation
(achieved_goal, desired_goal, observation), so the network shape transfers
without modification. That is a property of the goal-conditioned encoding, not a
trick: the policy sees its own position, its goal, and its velocity, and nothing
that names the layout. It therefore CANNOT identify which maze it is in -- which
is exactly what makes this a fair test of whether it learned navigation or a
route.

THE OBSERVATION STATISTICS ARE A CONFOUND, AND ARE REPORTED
`obs_rms` is fitted to the training map. A larger maze spans a wider coordinate
range, so a transferred policy sees inputs outside the distribution its
normaliser was built for. That is part of what "transfer" means here and is not
corrected; `--refit-rms` re-estimates the statistics on the target map from a
random policy, which separates "the policy does not generalise" from "the
normaliser does not".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gymnasium as gym  # noqa: E402

from envs.adapters import adapt_observations  # noqa: E402
from envs.continuous_constraints import _wall_boxes, signed_distance  # noqa: E402
from ppo.core import ActorCritic  # noqa: E402
from scripts.eval import _ObsNormalizer  # noqa: E402


def make(env_id):
    import gymnasium_robotics  # noqa: F401

    gym.register_envs(gymnasium_robotics)
    return adapt_observations(gym.make(env_id, continuing_task=False))


def refit_rms(env_id, steps=20000, seed=0):
    env = make(env_id)
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    buf = [obs]
    for _ in range(steps):
        obs, _r, term, trunc, _i = env.step(env.action_space.sample())
        buf.append(obs)
        if term or trunc:
            obs, _ = env.reset()
    env.close()
    a = np.asarray(buf, dtype=np.float64)
    return {"mean": a.mean(0), "var": a.var(0), "count": float(len(a))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--env-id", required=True, help="the TARGET maze")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--refit-rms", action="store_true")
    p.add_argument("--out-json", default=None)
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()

    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    trained_on = ck["args"].get("env_id", "?")
    env = make(a.env_id)
    walls = _wall_boxes(env.unwrapped.maze)

    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(env.action_space.shape[0])
    agent = ActorCritic(obs_dim, act_dim, continuous=True)
    agent.load_state_dict(ck["state_dict"], strict=True)
    agent.eval()

    rms = refit_rms(a.env_id, seed=a.seed) if a.refit_rms else ck.get("obs_rms")
    nz = _ObsNormalizer(rms) if rms is not None else (lambda o: o)

    S, L, D = [], [], []
    for ep in range(a.episodes):
        obs, _ = env.reset(seed=a.seed + 10_000 + ep)
        term = trunc = False
        n = 0
        while not (term or trunc):
            act = agent.act(nz(obs), deterministic=True)
            obs, _r, term, trunc, _i = env.step(np.asarray(act, np.float32))
            n += 1
            D.append(signed_distance(obs[0:2], walls))
        S.append(float(term))
        L.append(n)
    env.close()

    D = np.asarray(D)
    out = {
        "checkpoint": a.checkpoint,
        "trained_on": trained_on,
        "evaluated_on": a.env_id,
        "in_distribution": trained_on == a.env_id,
        "refit_rms": bool(a.refit_rms),
        "episodes": a.episodes,
        "success_rate": float(np.mean(S)),
        "mean_length": float(np.mean(L)),
        "median_wall_distance": float(np.median(D)),
        "frac_steps_hugging_wall": float(np.mean(D < 0.15)),
    }
    if not a.quiet:
        tag = "IN-DIST" if out["in_distribution"] else "TRANSFER"
        print(f"{tag:>9}  {trained_on} -> {a.env_id}"
              f"{' (rms refit)' if a.refit_rms else ''}: "
              f"success={out['success_rate']:.3f} len={out['mean_length']:.1f} "
              f"clear={out['median_wall_distance']:.3f}")
    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out_json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
