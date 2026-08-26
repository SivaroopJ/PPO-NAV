#!/usr/bin/env python
"""Learning curves for the PPO-SR comparison: one line per ARM, aggregated over seeds.

PPO_SR.md section 9 asks for success rate, average return and collision rate against
environment steps, plus final distance. Three of those come from `sr.csv`, which
`ppo_sr/train.py` writes once per iteration; the collision curve is not available during
training (measuring it would need a MuJoCo contact read on every step of every rollout),
so it is read from the `eval_sr.json` sidecars instead and drawn as an end-of-training
bar rather than a curve. Saying so here is cheaper than a curve that silently plots
something else.

Reads CSV, never tfevents: `EventAccumulator` silently downsamples past ~1000 points,
which is the reason `scripts/plot_curves.py` gives for the same choice.

    python scripts/plot_sr.py --maze hard --out figures/ppo_sr_hard.png
    python scripts/plot_sr.py --all --out figures/ppo_sr_curves.png
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ARMS = ["euclid_dense", "geodesic_progress", "euclid_terminal", "sr"]
LABEL = {
    "euclid_dense": "PPO + Euclidean (dense)",
    "geodesic_progress": "PPO + Geodesic (progress)",
    "euclid_terminal": "PPO + Euclidean (terminal)",
    "sr": "PPO + Sibling Rivalry",
}
COLOR = {
    "euclid_dense": "#d1495b",
    "geodesic_progress": "#2e86ab",
    "euclid_terminal": "#e8963a",
    "sr": "#3f8f5b",
}
PANELS = [
    ("success_rate", "success rate", (-0.02, 1.02)),
    ("raw_return_mean", "episodic return (env sparse)", None),
    ("d_to_goal_mean", "final distance to goal", None),
    ("accept_rate_c", r"SR: accept rate of $\tau^c$", (-0.02, 1.02)),
]


def _series(run_dir: Path, key: str):
    path = run_dir / "sr.csv"
    if not path.exists():
        return None
    xs, ys = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            v = row.get(key, "")
            if v in ("", "nan"):
                continue
            xs.append(float(row["global_step"]))
            ys.append(float(v))
    return (np.array(xs), np.array(ys)) if xs else None


def _aggregate(runs: list[Path], key: str, bins: int = 60):
    """Bin every seed onto a common step grid, then mean +- 1 std across seeds."""
    series = [s for s in (_series(r, key) for r in runs) if s is not None]
    if not series:
        return None
    hi = min(s[0].max() for s in series)
    grid = np.linspace(0, hi, bins)
    stacked = []
    for xs, ys in series:
        idx = np.clip(np.searchsorted(xs, grid), 0, len(ys) - 1)
        stacked.append(ys[idx])
    m = np.vstack(stacked)
    return grid, m.mean(0), m.std(0), len(series)


def _runs_for(maze: str, arm: str) -> list[Path]:
    return [Path(p) for p in sorted(glob.glob(f"runs/*sr_{maze}_{arm}__*__sr__*"))]


def plot_maze(ax_row, maze: str, show_ylabel: bool):
    for ax, (key, ylabel, ylim) in zip(ax_row, PANELS):
        drew = False
        for arm in ARMS:
            runs = _runs_for(maze, arm)
            if not runs:
                continue
            agg = _aggregate(runs, key)
            if agg is None:
                continue
            grid, mean, std, n = agg
            ax.plot(grid, mean, color=COLOR[arm], lw=1.6,
                    label=f"{LABEL[arm]} (n={n})" if show_ylabel else None)
            if n > 1:
                ax.fill_between(grid, mean - std, mean + std, color=COLOR[arm], alpha=0.15,
                                lw=0)
            drew = True
        ax.set_xlabel("environment steps")
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(alpha=0.25, lw=0.5)
        if show_ylabel:
            ax.set_ylabel(ylabel)
        if not drew:
            ax.text(0.5, 0.5, "no runs", ha="center", va="center", transform=ax.transAxes,
                    color="0.5")
    ax_row[0].set_title(f"{maze}", loc="left", fontweight="bold")


def collision_table(mazes: list[str]) -> str:
    lines = []
    for maze in mazes:
        for arm in ARMS:
            vals = []
            for run in _runs_for(maze, arm):
                p = run / "eval_sr.json"
                if p.exists():
                    vals.append(json.loads(p.read_text()))
            if vals:
                cs = np.array([v["mean_collision_step_rate"] for v in vals])
                sr = np.array([v["success_rate"] for v in vals])
                lines.append(f"{maze:<7} {arm:<18} collision_step {cs.mean():.3f}+-{cs.std():.3f}"
                             f"  success {sr.mean():.3f}+-{sr.std():.3f}  (n={len(vals)})")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maze", default=None, choices=("easy", "medium", "hard"))
    ap.add_argument("--all", action="store_true", help="one row per maze")
    ap.add_argument("--out", default="figures/ppo_sr_curves.png")
    ap.add_argument("--dpi", type=int, default=150)
    a = ap.parse_args()

    mazes = ["easy", "medium", "hard"] if a.all or a.maze is None else [a.maze]
    fig, axes = plt.subplots(len(mazes), len(PANELS),
                             figsize=(4.1 * len(PANELS), 3.1 * len(mazes)), squeeze=False)
    for i, maze in enumerate(mazes):
        plot_maze(axes[i], maze, show_ylabel=True)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=len(ARMS), frameon=False,
                   bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("PPO + Sibling Rivalry vs dense-reward baselines "
                 "(mean +- 1 std across seeds)", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight")
    print(f"wrote {a.out}")
    tbl = collision_table(mazes)
    if tbl:
        print("\ncollision / success from eval_sr.json sidecars:\n" + tbl)


if __name__ == "__main__":
    main()
