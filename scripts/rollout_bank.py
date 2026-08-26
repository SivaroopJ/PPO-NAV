#!/usr/bin/env python
"""Dump matched Track B rollouts across several bank maps, for the viewer.

Same JSON schema as `scripts/rollout_sr.py` so ONE page renders both tracks, keyed by map.
Every arm runs on the SAME evaluation seeds on each map, so start, goal and geometry are
identical and the only thing that differs between two trajectories is the policy.

The point of showing several MAPS rather than several episodes on one map is that Track B's
claim is about geometry the policy has never seen. A single map cannot show that; five can.

Arms are discovered from the run directories, so an arm that has not been trained is simply
absent rather than a crash.

    python scripts/rollout_bank.py --split test --episodes 8 --out artifacts/src/obs_bank.json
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

#: (key, run-name pattern, BC checkpoint dir, label). `None` pattern = not an RL run.
ARMS = [
    ("expert",    None,                 None,             "Expert (planner)"),
    ("bc",        None,                 "bcobs__bank",    "BC (24-d, 20 maps)"),
    ("bc8",       None,                 "bcobs8__bank",   "BC (8-d ablation)"),
    ("ppo",       "obs_euclid_dense",   None,             "PPO + obstacle obs"),
    ("ppo_sr",    "obs_sr",             None,             "PPO-SR + obstacle obs"),
    ("bc_ppo",    "bcobs_euclid_dense", None,             "BC -> PPO"),
    ("bc_ppo_sr", "bcobs_sr",           None,             "BC -> PPO-SR"),
]


def _norm(rms):
    if rms is None:
        return lambda o: np.asarray(o, np.float32)
    mean, var = np.asarray(rms["mean"]), np.asarray(rms["var"])
    return lambda o: np.clip((o - mean) / np.sqrt(var + 1e-8), -10, 10).astype(np.float32)


def _policy_from(ckpt: Path, obs_dim: int, n_act: int):
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    ag = ActorCritic(obs_dim, n_act, continuous=True)
    # A shape error here is the guard working, not a bug: an 8-d checkpoint must not load
    # into a 24-d actor. Surface it with the arm named rather than a bare RuntimeError.
    try:
        ag.load_state_dict(c["state_dict"])
    except RuntimeError as e:
        raise SystemExit(f"{ckpt}: observation width mismatch -- {e}") from e
    ag.eval()
    n = _norm(c.get("obs_rms"))
    return lambda o: ag.act(n(o), deterministic=True), c


def _build_env(name, lidar_cfg):
    import gymnasium_robotics  # noqa: F401

    from envs.adapters import adapt_observations
    from envs.lidar import LidarConfig, LidarObservationWrapper
    from ppo_sr.test_mazes import HORIZON, maze_map

    gym.register_envs(gymnasium_robotics)
    e = gym.make("PointMaze_Large-v3", maze_map=maze_map(name),
                 continuing_task=False, max_episode_steps=HORIZON)
    if lidar_cfg and lidar_cfg.get("enabled"):
        e = LidarObservationWrapper(e, LidarConfig(**lidar_cfg))
    return adapt_observations(e)


def _episodes(act, env, u, walls, episodes, seed, delta=0.45):
    from envs.continuous_constraints import signed_distance

    out = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + 10_000 + ep)
        goal = np.asarray(u.goal, float).copy()
        pts = [np.asarray(u.data.qpos[:2], float).copy()]
        hits, clr = [], []
        done = False
        while not done:
            obs, _r, term, trunc, _ = env.step(np.asarray(act(obs), np.float32))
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


def main() -> None:
    from envs.continuous_constraints import _wall_boxes
    from envs.planner import ControllerConfig, MazePlanner, PlannerConfig, PlannerPolicy
    from ppo_sr.test_mazes import FAMILY, TIER, TRAP, split

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--maps", nargs="*", default=None, help="override the split")
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    names = a.maps or split(a.split)
    lid24 = {"enabled": True, "n_rays": 16, "frame": "world",
             "max_range": 2.0, "agent_radius": 0.1, "no_hit": 1.0}
    data = {}

    for name in names:
        env24 = _build_env(name, lid24)
        u = env24.unwrapped
        walls = _wall_boxes(u.maze)
        d = {"maze": name, "family": FAMILY[name], "tier": TIER[name],
             "trap": round(TRAP[name], 2), "split": a.split,
             "walls": [[round(float(v), 3) for v in b] for b in walls],
             "delta": 0.45, "episodes": a.episodes, "eval_seed": a.seed,
             "train_seed": a.train_seed, "arms": []}

        for key, pat, bcdir, label in ARMS:
            if key == "expert":
                pol = PlannerPolicy(
                    MazePlanner(u.maze, boxes=None,
                                cfg=PlannerConfig(clearance_weight=4.0,
                                                  prefer_clearance=0.45)),
                    ControllerConfig(speed=10.0, lookahead=0.45))
                pol.reset()

                def act(o, _p=pol):
                    return _p.act(o)
                eps = _episodes(act, env24, u, walls, a.episodes, a.seed)
            else:
                ck = (Path("runs") / bcdir / "model.pt") if bcdir else None
                if ck is None:
                    g = sorted(glob.glob(
                        f"runs/*__{pat}__{a.train_seed}__sr__*/model.pt"))
                    if not g:
                        continue
                    ck = Path(g[-1])
                if not ck.exists():
                    continue
                blob = torch.load(ck, map_location="cpu", weights_only=False)
                lid = blob["args"].get("lidar") or {}
                # An 8-d arm needs its OWN env: the observation width is part of the
                # policy, and feeding it 24 floats would be a different function.
                e = env24 if lid.get("enabled") else _build_env(name, None)
                uu = e.unwrapped
                obs_dim = int(np.prod(e.observation_space.shape))
                act, _ = _policy_from(ck, obs_dim, e.action_space.shape[0])
                eps = _episodes(act, e, uu, _wall_boxes(uu.maze), a.episodes, a.seed)
                if e is not env24:
                    e.close()
            d["arms"].append({
                "key": key, "label": label, "episodes": eps,
                "success": float(np.mean([x["success"] for x in eps])),
                "coll_ep": float(np.mean([x["contacts"] > 0 for x in eps])),
            })
        env24.close()
        line = "  ".join(f"{x['label'].split('(')[0].strip()[:12]} {x['success']:.2f}"
                         for x in d["arms"])
        print(f"{name:<16} tier={d['tier']:<6} trap={d['trap']:<5} | {line}", flush=True)
        data[name] = d

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {a.out} ({Path(a.out).stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
