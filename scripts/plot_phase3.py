#!/usr/bin/env python
"""Figure for week 3 Phase 3 (BC -> PPO handoff).

    python scripts/plot_phase3.py

The headline is a NEGATIVE result and the training curve is what carries it: PPO
does not fail to improve the BC policy, it actively degrades it, monotonically,
from the first update. A bar chart of final numbers alone would look like "BC init
helps a lot" and would hide that.
"""

from __future__ import annotations

import csv
import glob
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
COL = {"random init": "#c44e52", "BC init": "#1b6ca8", "BC+value init": "#2e8b57",
       "BC only": "#7b4ea3", "planner": "#111111"}


def rolling_success(d, bins=60):
    rows = list(csv.DictReader(open(d + "episodes.csv")))
    if not rows:
        return None, None
    step = np.array([float(r["global_step"]) for r in rows])
    ok = np.array([float(r["episodic_return"]) > 0.5 for r in rows])
    edges = np.linspace(0, step.max(), bins + 1)
    idx = np.digitize(step, edges) - 1
    xs, ys = [], []
    for b in range(bins):
        m = idx == b
        if m.sum() >= 5:
            xs.append(0.5 * (edges[b] + edges[b + 1]))
            ys.append(ok[m].mean())
    return np.array(xs), np.array(ys)


def load_eval(d):
    for n in ("eval_greedy.json", "eval.json"):
        if os.path.exists(d + n):
            return json.load(open(d + n))
    return None


def collect():
    out = {}
    for pat, arm in [("runs/*ppo_pm3_*/", "random init"),
                     ("runs/*ppo_bcinit_*/", "BC init"),
                     ("runs/*ppo_bcvinit_*/", "BC+value init")]:
        for d in sorted(glob.glob(str(ROOT) + "/" + pat)):
            m = re.search(r"(Medium|Large)-v3", d)
            if not m:
                continue
            out.setdefault((m.group(1), arm), []).append(d)
    return out


def bc_only():
    out = {}
    for d in glob.glob(str(ROOT / "runs/bc__PointMaze_*") + "/"):
        m = re.search(r"(Medium|Large)-v3", d)
        if m:
            out.setdefault(m.group(1), []).append(
                json.load(open(d + "eval_greedy.json"))["success_rate"])
    return out


def main():
    runs, bconly = collect(), bc_only()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for r, mp in enumerate(["Medium", "Large"]):
        ax = axes[r, 0]
        for arm in ["random init", "BC init", "BC+value init"]:
            curves = [rolling_success(d) for d in runs.get((mp, arm), [])]
            curves = [c for c in curves if c[0] is not None]
            if not curves:
                continue
            n = min(len(c[0]) for c in curves)
            X = curves[0][0][:n]
            Y = np.stack([c[1][:n] for c in curves])
            ax.plot(X, Y.mean(0), color=COL[arm], lw=2, label=arm)
            ax.fill_between(X, Y.min(0), Y.max(0), color=COL[arm], alpha=0.16, lw=0)
        b = np.mean(bconly[mp])
        ax.axhline(b, color=COL["BC only"], ls="--", lw=2, label="BC only (no PPO)")
        ax.axhline(1.0, color=COL["planner"], ls=":", lw=1.5, label="planner")
        ax.set_xlabel("environment steps"); ax.set_ylabel("training success (binned)")
        ax.set_ylim(0, 1.05); ax.set_title(f"{mp} — PPO degrades the BC policy", fontsize=11, loc="left")
        if r == 0:
            ax.legend(fontsize=8, frameon=False, loc="lower left", ncol=2)
        ax.grid(alpha=0.25)

        ax = axes[r, 1]
        arms = ["random init", "BC init", "BC+value init", "BC only"]
        vals, errs = [], []
        for arm in arms:
            if arm == "BC only":
                v = bconly[mp]
            else:
                v = [load_eval(d)["success_rate"] for d in runs.get((mp, arm), [])]
            vals.append(np.mean(v)); errs.append(np.std(v))
        bars = ax.bar(range(len(arms)), vals, yerr=errs, capsize=4,
                      color=[COL[a] for a in arms], edgecolor="white")
        ax.axhline(1.0, color=COL["planner"], ls=":", lw=1.5)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(["random\ninit", "BC\ninit", "BC+value\ninit", "BC only\n(no PPO)"], fontsize=9)
        ax.set_ylabel("success rate (500 eps, greedy)"); ax.set_ylim(0, 1.12)
        ax.set_title(f"{mp} — final policy", fontsize=11, loc="left")
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v + 0.03, f"{v:.3f}",
                    ha="center", fontsize=9, weight="bold")

    fig.suptitle("Week 3 Phase 3 — BC → unchanged PPO. Every arm starts at the BC policy and falls.",
                 fontsize=13, weight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = ROOT / "figures/phase3_bc_to_ppo.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
