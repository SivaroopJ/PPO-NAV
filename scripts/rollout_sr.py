#!/usr/bin/env python
"""Dump matched PPO-SR / BC->PPO-SR / BC / expert rollouts as JSON for the viewer.

Every arm is run on the SAME evaluation seeds, which on PointMaze fixes the start and
goal jitter exactly, so the viewer can put two policies on one maze and the only thing
that differs is the policy. Wall geometry travels with the data (reconstructed from the
checkpoint's own `maze_map`) so a page cannot draw a different maze than the one the
policy ran on.

Per step it records position and whether MuJoCo reported a wall contact
(`data.ncon > 1`; the ball always rests on the floor, so `ncon == 1` is contact-free).
That per-step flag is what lets the page mark exactly WHERE a policy scrapes, which is
the thing a success rate cannot show.

    python scripts/rollout_sr.py --maze hard --episodes 12 --out artifacts/src/sr_hard.json
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gymnasium as gym  # noqa: E402

from ppo.core import ActorCritic  # noqa: E402

ARMS = [
    ("expert",       None,                 "Expert (planner)"),
    ("bc",           "bc",                 "BC only"),
    ("ppo",          "sr_{m}_euclid_dense", "PPO"),
    ("ppo_sr",       "sr_{m}_sr",          "PPO-SR"),
    ("bc_ppo",       "bcsr_{m}_euclid_dense", "BC -> PPO"),
    ("bc_ppo_sr",    "bcsr_{m}_sr",        "BC -> PPO-SR"),
]


def _norm(rms):
    if rms is None:
        return lambda o: np.asarray(o, np.float32)
    mean, var = np.asarray(rms["mean"]), np.asarray(rms["var"])
    return lambda o: np.clip((o - mean) / np.sqrt(var + 1e-8), -10, 10).astype(np.float32)


def _episodes(policy, env, u, walls, episodes, seed, delta=0.45):
    from envs.continuous_constraints import signed_distance

    out = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + 10_000 + ep)
        if hasattr(policy, "reset"):
            policy.reset()
        goal = np.asarray(u.goal, float).copy()
        pts = [np.asarray(u.data.qpos[:2], float).copy()]
        hits, clr = [], []
        done = False
        while not done:
            a = policy.act(obs)
            obs, _r, term, trunc, _ = env.step(np.asarray(a, np.float32))
            p = np.asarray(u.data.qpos[:2], float).copy()
            pts.append(p)
            hits.append(int(u.data.ncon > 1))
            clr.append(float(signed_distance(p, walls)))
            done = term or trunc
        pts = np.array(pts)
        out.append({
            "ep": ep,
            "xy": [[round(float(v), 4) for v in q] for q in pts],
            "hit": hits,
            "goal": [round(float(v), 4) for v in goal],
            "success": int(np.linalg.norm(pts[-1] - goal) <= delta),
            "contacts": int(sum(hits)),
            "min_clear": round(float(min(clr)), 4) if clr else None,
            "steps": len(hits),
            "path": round(float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()), 3),
        })
    return out


class _Ckpt:
    def __init__(self, ck):
        c = torch.load(ck, map_location="cpu", weights_only=False)
        self.args = c["args"]
        self.sd = c["state_dict"]
        self.rms = c.get("obs_rms")


def main() -> None:
    import gymnasium_robotics  # noqa: F401

    from envs.adapters import adapt_observations
    from envs.continuous_constraints import _wall_boxes
    from envs.planner import ControllerConfig, MazePlanner, PlannerConfig, PlannerPolicy

    gym.register_envs(gymnasium_robotics)

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maze", required=True)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-seed", type=int, default=1)
    ap.add_argument("--prefer-clearance", type=float, default=0.45)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import yaml
    ref = yaml.safe_load(Path(f"configs/ppo_sr/sr_{a.maze}_sr.yaml").read_text())
    env = adapt_observations(gym.make(ref["env_id"], **ref["env_kwargs"]))
    u = env.unwrapped
    walls = _wall_boxes(u.maze)

    data = {
        "maze": a.maze,
        "walls": [[round(float(v), 3) for v in b] for b in walls],
        "delta": 0.45,
        "episodes": a.episodes,
        "eval_seed": a.seed,
        "train_seed": a.train_seed,
        "arms": [],
    }

    for key, pat, label in ARMS:
        if key == "expert":
            pol = PlannerPolicy(
                MazePlanner(u.maze, boxes=None,
                            cfg=PlannerConfig(clearance_weight=4.0,
                                              prefer_clearance=a.prefer_clearance)),
                ControllerConfig(speed=10.0, lookahead=0.7),
            )
            eps = _episodes(pol, env, u, walls, a.episodes, a.seed)
        else:
            if key == "bc":
                cks = sorted(glob.glob(f"runs/bcsr__{a.maze}__s0/model.pt"))
            else:
                cks = sorted(glob.glob(
                    f"runs/*__{pat.format(m=a.maze)}__{a.train_seed}__sr__*/model.pt"))
            if not cks:
                print(f"  skip {label}: no checkpoint")
                continue
            c = _Ckpt(cks[-1])
            ag = ActorCritic(int(np.prod(env.observation_space.shape)),
                             env.action_space.shape[0], continuous=True)
            ag.load_state_dict(c.sd)
            ag.eval()
            n = _norm(c.rms)

            class _P:
                def act(self, o):
                    return ag.act(n(o), deterministic=True)

            eps = _episodes(_P(), env, u, walls, a.episodes, a.seed)

        succ = float(np.mean([e["success"] for e in eps]))
        coll = float(np.mean([e["contacts"] > 0 for e in eps]))
        print(f"  {label:<18} success {succ:.3f}  coll_ep {coll:.3f}")
        data["arms"].append({"key": key, "label": label, "episodes": eps,
                             "success": succ, "coll_ep": coll})

    env.close()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {a.out} ({Path(a.out).stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
