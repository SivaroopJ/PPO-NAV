#!/usr/bin/env python
"""PPO-SR vs BC -> PPO-SR, episode by episode, on IDENTICAL tasks.

Aggregate rates say whether the collision number moved. They cannot say WHY, and in
particular they cannot distinguish "BC taught better local obstacle handling" from
"BC changed which route the policy explores, and the new route happens to pass fewer
walls". Those have different implications and the same summary statistic.

So this pairs the two policies on the SAME evaluation seeds -- which on PointMaze fixes
the start and goal jitter exactly -- and sorts every episode into the four cases:

    A  both succeed, neither collides          the uninteresting majority, counted anyway
    B  SR succeeds but COLLIDES                the failure mode BC is supposed to remove
    C  SR collides, BC->SR succeeds SAFELY     the win, if there is one
    D  SR succeeds, BC->SR FAILS               the regression, if there is one

A handful of representative trajectories from each are plotted, not thousands: the plot
is there to show a mechanism that the table already established.

    python scripts/sr_bc_cases.py --maze hard --episodes 200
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

BALL_CONTACT = 0.11


def _load(ckpt: Path):
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    a = c["args"]
    env = gym.make(a["env_id"], **a["env_kwargs"])
    from envs.adapters import adapt_observations
    env = adapt_observations(env)
    ag = ActorCritic(int(np.prod(env.observation_space.shape)),
                     env.action_space.shape[0], continuous=True)
    ag.load_state_dict(c["state_dict"])
    ag.eval()
    return ag, c.get("obs_rms"), env


def _norm(rms):
    if rms is None:
        return lambda o: o.astype(np.float32)
    mean, var = np.asarray(rms["mean"]), np.asarray(rms["var"])
    return lambda o: np.clip((o - mean) / np.sqrt(var + 1e-8), -10, 10).astype(np.float32)


def rollouts(ckpt: Path, episodes: int, seed: int) -> list[dict]:
    """Deterministic rollouts, recording the full path and every contact index.

    The env is rebuilt from the checkpoint's own `args`, so a run cannot be scored on
    geometry it did not train on by accident.
    """
    import gymnasium_robotics  # noqa: F401
    gym.register_envs(gymnasium_robotics)
    from envs.continuous_constraints import _wall_boxes, signed_distance

    ag, rms, env = _load(ckpt)
    n = _norm(rms)
    u = env.unwrapped
    walls = _wall_boxes(u.maze)

    out = []
    torch.manual_seed(seed)
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + 10_000 + ep)   # eval_sr.py's seeding, exactly
        goal = np.asarray(u.goal, float).copy()
        xy = [np.asarray(u.data.qpos[:2], float).copy()]
        contacts, clear = [], []
        done = False
        while not done:
            a = ag.act(n(obs), deterministic=True)
            obs, _r, term, trunc, _ = env.step(np.asarray(a, np.float32))
            p = np.asarray(u.data.qpos[:2], float).copy()
            xy.append(p)
            sd = float(signed_distance(p, walls))
            clear.append(sd)
            contacts.append(bool(u.data.ncon > 1))
            done = term or trunc
        xy = np.array(xy)
        out.append(dict(
            ep=ep, xy=xy, goal=goal, start=xy[0].copy(),
            contacts=np.array(contacts, bool),
            success=bool(np.linalg.norm(xy[-1] - goal) <= 0.45),
            n_contact=int(np.sum(contacts)),
            min_clear=float(np.min(clear)) if clear else float("nan"),
            steps=len(contacts),
            path=float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
        ))
    env.close()
    return out, walls


def classify(sr: dict, bc: dict) -> str:
    if sr["success"] and sr["n_contact"] == 0 and bc["success"] and bc["n_contact"] == 0:
        return "A"
    if sr["success"] and bc["success"] and sr["n_contact"] > 0 and bc["n_contact"] == 0:
        return "C"
    if sr["success"] and not bc["success"]:
        return "D"
    if sr["success"] and sr["n_contact"] > 0:
        return "B"
    return "other"


def plot(cases, sr_all, bc_all, walls, maze, out_png, per_case=2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    picks = []
    for c in ("B", "C", "D", "A"):
        for ep in cases.get(c, [])[:per_case]:
            picks.append((c, ep))
    if not picks:
        return None
    ncol = min(4, len(picks))
    nrow = int(np.ceil(len(picks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.4 * nrow), squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    for i, (c, ep) in enumerate(picks):
        ax = axes[i // ncol][i % ncol]
        ax.set_axis_on()
        for x0, y0, x1, y1 in walls:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                                   fc="0.82", ec="0.55", lw=0.5, zorder=0))
        for r, col, lab in ((sr_all[ep], "#c0392b", "PPO-SR"),
                            (bc_all[ep], "#1f77b4", "BC->PPO-SR")):
            ax.plot(r["xy"][:, 0], r["xy"][:, 1], color=col, lw=1.6, label=lab, zorder=2)
            hit = np.flatnonzero(r["contacts"])
            if hit.size:
                ax.scatter(r["xy"][hit + 1, 0], r["xy"][hit + 1, 1], s=26, marker="x",
                           color=col, lw=1.3, zorder=3)
        g = sr_all[ep]["goal"]
        ax.add_patch(plt.Circle(g, 0.45, fc="#2ca02c", alpha=0.20, zorder=1))
        ax.plot(*sr_all[ep]["start"], "ko", ms=5, zorder=4)
        ax.set_title(f"case {c} · ep {ep}\nSR {sr_all[ep]['n_contact']} hits, "
                     f"BC->SR {bc_all[ep]['n_contact']} hits", fontsize=8)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    axes[0][0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"{maze} maze — x marks a MuJoCo wall contact", fontsize=11)
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maze", required=True)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sr-seed", type=int, default=1, help="which training seed to pair")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-png", default=None)
    a = ap.parse_args()

    def one(prefix):
        g = sorted(glob.glob(f"runs/*__{prefix}_{a.maze}_sr__{a.sr_seed}__sr__*/model.pt"))
        if not g:
            raise SystemExit(f"no checkpoint for {prefix}_{a.maze}_sr seed {a.sr_seed}")
        return Path(g[-1])

    sr_ck, bc_ck = one("sr"), one("bcsr")
    print(f"SR      {sr_ck}\nBC->SR  {bc_ck}")
    sr_all, walls = rollouts(sr_ck, a.episodes, a.seed)
    bc_all, _ = rollouts(bc_ck, a.episodes, a.seed)

    # The pairing is only meaningful if the two really saw the same task.
    for x, y in zip(sr_all, bc_all):
        assert np.allclose(x["goal"], y["goal"]) and np.allclose(x["start"], y["start"]), (
            "paired episodes disagree on start/goal -- the comparison is not matched"
        )

    cases: dict[str, list[int]] = {}
    for i, (x, y) in enumerate(zip(sr_all, bc_all)):
        cases.setdefault(classify(x, y), []).append(i)

    def agg(rs, key):
        return float(np.mean([r[key] for r in rs]))

    rep = {
        "maze": a.maze, "episodes": a.episodes, "eval_seed": a.seed,
        "train_seed": a.sr_seed,
        "case_counts": {k: len(v) for k, v in sorted(cases.items())},
        "case_fractions": {k: len(v) / a.episodes for k, v in sorted(cases.items())},
        "ppo_sr": {k: agg(sr_all, k) for k in
                   ("success", "n_contact", "min_clear", "steps", "path")},
        "bc_ppo_sr": {k: agg(bc_all, k) for k in
                      ("success", "n_contact", "min_clear", "steps", "path")},
        "examples": {k: v[:5] for k, v in sorted(cases.items())},
    }
    print(json.dumps(rep, indent=2))
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(rep, indent=2))
    png = plot(cases, sr_all, bc_all, walls, a.maze,
               a.out_png or f"figures/sr_bc_cases_{a.maze}.png")
    if png:
        print(f"wrote {png}")


if __name__ == "__main__":
    main()
