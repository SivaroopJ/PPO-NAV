#!/usr/bin/env python
"""Contact sheet of the maze bank, and the Section B summary figure.

Two panels, because the bank has two properties a reader needs to check independently:
the GEOMETRY is varied (eight structural families, eleven sizes) and the DIFFICULTY is
real (trap ratios spanning 1.0 to 7.0). A wall of grids shows the first; the trap
histogram shows the second.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib                                                  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
from matplotlib.patches import Rectangle                           # noqa: E402

from ppo_sr.test_mazes import FAMILY, MAZES, SPLIT, TIER, TRAP, maze_map  # noqa: E402

SPLIT_OF = {n: s for s in SPLIT for n in SPLIT[s]}
EDGE = {"train": "#8A9AA5", "val": "#C9A44F", "test": "#B8541F"}


def contact_sheet(out="figures/ppo_sr_test_mazes.png"):
    names = sorted(MAZES)
    ncol = 6
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.5 * nrow), squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    for i, n in enumerate(names):
        ax = axes[i // ncol][i % ncol]
        ax.set_axis_on()
        m = maze_map(n)
        H, W = len(m), len(m[0])
        for r in range(H):
            for c in range(W):
                v = str(m[r][c])
                if v == "1":
                    ax.add_patch(Rectangle((c, H - 1 - r), 1, 1, fc="0.80", ec="0.6", lw=.3))
                elif v == "r":
                    ax.add_patch(Rectangle((c, H - 1 - r), 1, 1, fc="#2E6F9E", alpha=.75))
                elif v == "g":
                    ax.add_patch(Rectangle((c, H - 1 - r), 1, 1, fc="#3F8A5C", alpha=.75))
        sp = SPLIT_OF[n]
        for s in ax.spines.values():
            s.set_edgecolor(EDGE[sp]); s.set_linewidth(2.0 if sp == "test" else 1.2)
        ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{n}\n{TIER[n]} · trap {TRAP[n]:.1f}× · {sp}", fontsize=7)
    fig.suptitle("Track B maze bank — 30 generated, planner-validated mazes\n"
                 "blue = reset cells, green = goal cells; orange border = held-out test map",
                 fontsize=12)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def trap_hist(out="figures/ppo_sr_bank_traps.png"):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    tr = np.array([TRAP[n] for n in MAZES])
    ax[0].hist(tr, bins=np.arange(1, 8, 0.5), color="#1F6F7C", edgecolor="white")
    # The two hand-built Track A mazes, for scale. They are NOT in this bank -- the line
    # is there so a reader can see the bank spans and exceeds the difficulty it replaces.
    for v, lab in ((1.6, "A: medium"), (5.3, "A: hard")):
        ax[0].axvline(v, color="#B8541F", ls="--", lw=1.2)
        ax[0].text(v, ax[0].get_ylim()[1] * .92, f" {lab}", fontsize=7.5, color="#B8541F")
    ax[0].set_xlabel("greedy-descent trap ratio (geodesic ÷ straight-line at the decoy tip)")
    ax[0].set_ylabel("mazes")
    ax[0].set_title("Difficulty spans and exceeds Track A", fontsize=10)

    fams = sorted({FAMILY[n] for n in MAZES})
    cnt = [sum(FAMILY[n] == f for n in MAZES) for f in fams]
    ax[1].barh(fams, cnt, color="#6B7A82")
    ax[1].set_xlabel("mazes"); ax[1].set_title("Eight structural families", fontsize=10)
    for s in ("top", "right"):
        ax[0].spines[s].set_visible(False); ax[1].spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(contact_sheet())
    print(trap_hist())
