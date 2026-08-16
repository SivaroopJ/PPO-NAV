#!/usr/bin/env python
"""An annotated picture of GridNav and of what the policy actually receives.

Two panels, because the interesting thing about this environment is the gap
between them:

  left   -- the world, rendered at cell resolution with a legend
  right  -- the observation, plane by plane, as the flat float32 vector the MLP
            sees (one square per grid cell, one row of squares per plane)

The right panel is the point. `RESULTS_CONSTRAINTS.md` attributes the static
family's ceiling to this encoding: the forbidden regions are resampled every
episode and appear at ABSOLUTE coordinates, so nothing the policy learns about
"a forbidden cell to my left" transfers between episodes.

    python scripts/plot_env.py --config configs/gridnav_c_static.yaml \
        --out figures/gridnav_env.png
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import envs  # noqa: F401  -- registers GridNav-v0
from envs.grid_nav import GridNavConfig, GridNavEnv

# Matches envs/grid_nav.py::_render_rgb exactly, so the figure and `make record`
# cannot drift apart.
COLOURS = {
    "empty": "#f5f5f5",
    "wall": "#464646",
    "reward": "#f0c83c",
    "latent": "#968cd2",
    "trigger": "#fae678",
    "active": "#e67828",
    "hazard": "#c83c3c",
    "goal": "#3cb44b",
    "agent": "#005ac8",
}


@dataclass
class Args:
    config: str = "configs/gridnav_c_static.yaml"
    """training YAML whose env block is drawn"""
    seed: int = 3
    out: str = "figures/gridnav_env.png"
    dpi: int = 160


def build_env(config: str) -> GridNavEnv:
    from ppo.config import parse_args as parse_train_args

    train = parse_train_args(["--config", config])
    return GridNavEnv(cfg=train.env, render_mode="ansi"), train


def cell_colour(env: GridNavEnv, r: int, c: int) -> str:
    if (r, c) == tuple(env._agent):
        return COLOURS["agent"]
    if (r, c) == tuple(env._goal):
        return COLOURS["goal"]
    if env._walls[r, c]:
        return COLOURS["wall"]
    if env._hazards.any() and env._hazards[r, c]:
        return COLOURS["hazard"]
    if env._constraints is not None:
        if env._constraints.active_mask()[r, c]:
            return COLOURS["active"]
        if env._constraints.trigger_mask()[r, c]:
            return COLOURS["trigger"]
        if env._constraints.latent_mask()[r, c]:
            return COLOURS["latent"]
    if env.cfg.n_reward_tiles and env._reward_tiles[r, c] > 0:
        return COLOURS["reward"]
    return COLOURS["empty"]


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    args = tyro.cli(Args)
    env, train = build_env(args.config)
    obs, info = env.reset(seed=args.seed)
    n = env.cfg.size

    fig = plt.figure(figsize=(13.5, 6.2))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.18)

    # ---------------------------------------------------------------- the world
    ax = fig.add_subplot(grid[0, 0])
    for r in range(n):
        for c in range(n):
            ax.add_patch(
                plt.Rectangle(
                    (c, n - 1 - r), 1, 1, facecolor=cell_colour(env, r, c),
                    edgecolor="#c8c8c8", linewidth=1.0,
                )
            )
    # Row 0 is the TOP row -- label the axes so the convention is visible rather
    # than something you have to remember.
    ax.set_xlim(0, n)
    ax.set_ylim(0, n)
    ax.set_xticks(np.arange(n) + 0.5)
    ax.set_xticklabels(range(n), fontsize=8)
    ax.set_yticks(np.arange(n) + 0.5)
    ax.set_yticklabels(range(n - 1, -1, -1), fontsize=8)
    ax.set_xlabel("column", fontsize=9)
    ax.set_ylabel("row  (0 = TOP)", fontsize=9)
    ax.set_aspect("equal")
    ax.set_title(
        f"{Path(args.config).stem}   {n}x{n},  max_steps={env.max_steps}\n"
        f"shortest legal path to goal = {info['shortest_path']} "
        f"(manhattan = {info['manhattan']})",
        fontsize=10, loc="left",
    )

    present = [("agent", "agent"), ("goal", "goal")]
    if env.cfg.n_walls:
        present.append(("wall", "wall (impassable)"))
    if env.cfg.n_hazards:
        present.append(("hazard", "hazard (terminates)"))
    if env._constraints is not None:
        present.append(("active", "forbidden NOW -- bounce + penalty"))
        if env._constraints.latent_mask().any():
            present.append(("latent", "dormant (forbidden later)"))
        if env._constraints.trigger_mask().any():
            present.append(("trigger", "trigger (arms the lockout)"))
    ax.legend(
        handles=[mpatches.Patch(facecolor=COLOURS[k], label=v) for k, v in present],
        loc="upper left", bbox_to_anchor=(0, -0.10), frameon=False, fontsize=8, ncol=2,
    )

    # --------------------------------------------------- what the policy sees
    ax2 = fig.add_subplot(grid[0, 1])
    side = env._obs_side
    planes = obs.reshape(len(env.plane_names), side, side)
    pad = 0.6
    for i, name in enumerate(env.plane_names):
        x0 = i * (side + pad)
        for r in range(side):
            for c in range(side):
                v = float(planes[i, r, c])
                ax2.add_patch(
                    plt.Rectangle(
                        (x0 + c, side - 1 - r), 1, 1,
                        facecolor=str(1.0 - 0.85 * v),  # 1.0 -> white, 0.0 -> dark
                        edgecolor="#dcdcdc", linewidth=0.4,
                    )
                )
        ax2.text(x0 + side / 2, -0.9, name, ha="center", va="top", fontsize=8.5)
    ax2.set_xlim(-0.4, len(env.plane_names) * (side + pad))
    ax2.set_ylim(-2.4, side + 0.4)
    ax2.set_aspect("equal")
    ax2.axis("off")
    ax2.set_title(
        f"what the MLP receives: {obs.size} floats "
        f"= {len(env.plane_names)} planes x {side}x{side}, flattened\n"
        "every plane is in ABSOLUTE grid coordinates, and the regions are "
        "resampled every episode",
        fontsize=10, loc="left",
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}  ({obs.size} inputs, planes={env.plane_names})")


if __name__ == "__main__":
    main()
