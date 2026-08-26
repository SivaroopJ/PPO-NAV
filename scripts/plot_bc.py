#!/usr/bin/env python
"""Figures for week 3 Phase 2 (behavioural cloning).

    python scripts/plot_bc.py --trajs <scratch>/trajs.json

Writes figures/bc_summary.png and figures/bc_trajectories.png.

Scalar tables hide what the trajectory plot makes obvious -- the same argument
`scripts/rollout_pointmaze.py` makes at length. Here it is that BC and PPO differ
not by a few percent of success but by whether the ball reaches the goal at all.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
C = {"planner": "#111111", "BC": "#1b6ca8", "PPO": "#c44e52", "oracle": "#dd8452", "random": "#999999"}


def collect_bc():
    out = {}
    for d in sorted(glob.glob(str(ROOT) + "/runs/bc__*/")):
        m = re.search(r"bc__(.+?)__(\d)__\d+/$", d)
        g = json.load(open(d + "eval_greedy.json"))
        s = json.load(open(d + "bc_summary.json"))
        out.setdefault(m.group(1), []).append((int(m.group(2)), g, s))
    return {k: sorted(v) for k, v in out.items()}


def panel_success(ax, bc):
    maps = ["UMaze", "Medium", "Large"]
    keys = {"UMaze": "PointMaze_UMaze-v3__expert", "Medium": "PointMaze_Medium-v3__expert",
            "Large": "PointMaze_Large-v3__expert"}
    series = {
        "planner": [1.000, 1.000, 1.000],
        "BC": [float(np.mean([g["success_rate"] for _s, g, _b in bc[keys[m]]])) for m in maps],
        "PPO": [1.000, 0.400, 0.381],
        "random": [0.231, 0.140, 0.106],
    }
    err = {"BC": [float(np.std([g["success_rate"] for _s, g, _b in bc[keys[m]]])) for m in maps],
           "PPO": [0.0, 0.094, 0.176], "planner": [0, 0, 0], "random": [0, 0, 0]}
    x = np.arange(len(maps)); w = 0.2
    for i, (name, vals) in enumerate(series.items()):
        ax.bar(x + (i - 1.5) * w, vals, w, yerr=err[name], capsize=3,
               label=name, color=C[name], edgecolor="white", linewidth=0.6)
    ax.set_xticks(x); ax.set_xticklabels(maps)
    ax.set_ylabel("success rate"); ax.set_ylim(0, 1.30)
    ax.set_title("BC alone vs 1M-step PPO", fontsize=11, loc="left")
    ax.legend(fontsize=8, ncol=4, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, 1.02), columnspacing=1.0, handlelength=1.2)
    for i, m in enumerate(maps):
        if m != "UMaze":
            ax.annotate(f"{series['BC'][i]/series['PPO'][i]:.1f}x",
                        (x[i] - 0.5 * w, series["BC"][i] + 0.04),
                        ha="center", fontsize=9, weight="bold", color=C["BC"])


def panel_seed_spread(ax, bc):
    maps = ["UMaze", "Medium", "Large"]
    keys = {"UMaze": "PointMaze_UMaze-v3__expert", "Medium": "PointMaze_Medium-v3__expert",
            "Large": "PointMaze_Large-v3__expert"}
    ppo_seeds = {"UMaze": [1.0, 1.0, 1.0], "Medium": [0.432, 0.272, 0.496],
                 "Large": [0.254, 0.260, 0.630]}
    for i, m in enumerate(maps):
        b = [g["success_rate"] for _s, g, _x in bc[keys[m]]]
        ax.scatter([i - 0.12] * len(b), b, color=C["BC"], s=44, zorder=3,
                   label="BC" if i == 0 else None)
        ax.scatter([i + 0.12] * 3, ppo_seeds[m], color=C["PPO"], s=44, zorder=3,
                   label="PPO" if i == 0 else None)
        ax.plot([i - 0.12] * 2, [min(b), max(b)], color=C["BC"], lw=1.4)
        ax.plot([i + 0.12] * 2, [min(ppo_seeds[m]), max(ppo_seeds[m])], color=C["PPO"], lw=1.4)
    ax.set_xticks(range(len(maps))); ax.set_xticklabels(maps)
    ax.set_ylabel("success rate (per seed)"); ax.set_ylim(0, 1.08)
    ax.set_title("Seed spread collapses under BC", fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False)


def panel_clearance(ax, bc):
    pts = [("planner", 0.384, 0.052, "Medium"), ("planner", 0.382, 0.046, "Large"),
           ("PPO", 0.104, 0.677, "Medium"), ("PPO", 0.103, 0.793, "Large")]
    for m, key in [("Medium", "PointMaze_Medium-v3__expert"), ("Large", "PointMaze_Large-v3__expert")]:
        cl = float(np.mean([g["median_wall_distance"] for _s, g, _b in bc[key]]))
        hg = float(np.mean([g["frac_steps_hugging_wall"] for _s, g, _b in bc[key]]))
        pts.append(("BC", cl, hg, m))
    seen = set()
    for name, cl, hg, m in pts:
        ax.scatter(cl, hg, s=110, color=C[name], marker="o" if m == "Medium" else "^",
                   label=name if name not in seen else None, zorder=3)
        seen.add(name)
        ax.annotate(m[0], (cl, hg), fontsize=7, color="white", ha="center", va="center", zorder=4)
    ax.set_xlabel("median wall clearance"); ax.set_ylabel("fraction of steps hugging a wall")
    ax.set_title("BC inherits the demonstrator's clearance", fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)


def panel_curves(ax, bc):
    for key, lab in [("PointMaze_UMaze-v3__expert", "UMaze"),
                     ("PointMaze_Medium-v3__expert", "Medium"),
                     ("PointMaze_Large-v3__expert", "Large")]:
        h = bc[key][0][2]["history"]
        ax.plot([r["epoch"] for r in h], [r["val_mse"] for r in h], label=lab, lw=1.8)
    ax.set_xlabel("epoch"); ax.set_ylabel("validation action MSE"); ax.set_yscale("log")
    ax.set_title("BC fit (held-out episodes)", fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25)


def fig_summary(bc, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    panel_success(axes[0, 0], bc)
    panel_seed_spread(axes[0, 1], bc)
    panel_clearance(axes[1, 0], bc)
    panel_curves(axes[1, 1], bc)
    fig.suptitle("Week 3 Phase 2 — behavioural cloning, no environment interaction",
                 fontsize=13, weight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, dpi=150)
    print("wrote", out)


def fig_trajectories(trajs, out):
    maps = ["Medium", "Large"]
    pols = ["PPO", "BC", "planner"]
    fig, axes = plt.subplots(len(maps), len(pols), figsize=(12, 8))
    for r, m in enumerate(maps):
        walls = np.array(trajs["walls"][m])
        for c, p in enumerate(pols):
            ax = axes[r, c]
            for x0, y0, x1, y1 in walls:
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                                       facecolor="#d8d8d8", edgecolor="none", zorder=0))
            ok = 0
            for t in trajs["trajs"][m][p]:
                xy = np.array(t["xy"])
                ax.plot(xy[:, 0], xy[:, 1], lw=1.0, alpha=0.85,
                        color=C[p] if t["success"] else "#c44e52", zorder=2)
                ax.scatter(*xy[0], s=14, color="#2ca02c", zorder=3)
                ok += t["success"]
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{m} — {p}   {ok}/12 reach the goal", fontsize=10)
    fig.suptitle("12 episodes per policy, identical seeds. Green = start; red = failed episode.",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajs", required=True)
    a = ap.parse_args()
    bc = collect_bc()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig_summary(bc, ROOT / "figures/bc_summary.png")
    fig_trajectories(json.load(open(a.trajs)), ROOT / "figures/bc_trajectories.png")
