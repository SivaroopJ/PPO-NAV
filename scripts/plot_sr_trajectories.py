#!/usr/bin/env python
"""Trajectory figures for PPO_SR.md section 11: what each arm actually does in the maze.

Two figures, from ONE shared set of (start, goal) episodes so the arms are literally
comparable:

  * `<out>`             one panel per arm: maze walls, start, goal, and rollouts, with
                        successes and failures drawn differently. On HARD the decoy tip
                        is annotated, so "PPO + Euclidean getting stuck" is visible as a
                        fact about the geometry rather than an assertion in prose.
  * `<out>_siblings`    the SR mechanism: sibling A, sibling B, both terminal states, and
                        the anti-goal each one is given -- which is the other's terminal
                        state. This is the panel that shows the algorithm is doing what
                        the paper says, rather than merely converging.

    python scripts/plot_sr_trajectories.py --maze hard --episodes 12
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gymnasium as gym  # noqa: E402

from ppo.core import ActorCritic  # noqa: E402

ARMS = ["euclid_dense", "geodesic_progress", "euclid_terminal", "sr"]
LABEL = {
    "euclid_dense": "PPO + Euclidean (dense)",
    "geodesic_progress": "PPO + Geodesic (progress)",
    "euclid_terminal": "PPO + Euclidean (terminal)",
    "sr": "PPO + Sibling Rivalry",
}


def _norm(obs, rms):
    if rms is None:
        return obs.astype(np.float32)
    mean, var = np.asarray(rms["mean"]), np.asarray(rms["var"])
    return np.clip((obs - mean) / np.sqrt(var + 1e-8), -10.0, 10.0).astype(np.float32)


def _load(ckpt_path: Path):
    import gymnasium_robotics

    from envs.adapters import adapt_observations

    gym.register_envs(gymnasium_robotics)
    ck = torch.load(ckpt_path, weights_only=False)
    a = ck["args"]
    env = adapt_observations(gym.make(a["env_id"], **a["env_kwargs"]))
    agent = ActorCritic(int(np.prod(env.observation_space.shape)),
                        env.action_space.shape[0], continuous=True)
    agent.load_state_dict(ck["state_dict"])
    agent.eval()
    return env, agent, ck.get("obs_rms"), a


def rollout(env, agent, rms, seed: int, deterministic: bool = True):
    obs, _ = env.reset(seed=seed)
    u = env.unwrapped
    goal = np.asarray(u.goal, float).copy()
    xs = [np.asarray(u.data.qpos[:2], float).copy()]
    done = False
    while not done:
        act = agent.act(_norm(obs, rms), deterministic=deterministic)
        obs, _r, term, trunc, _ = env.step(np.asarray(act, np.float32))
        xs.append(np.asarray(u.data.qpos[:2], float).copy())
        done = term or trunc
    xs = np.asarray(xs)
    return xs, goal, bool(np.linalg.norm(xs[-1] - goal) <= 0.45)


def draw_maze(ax, maze):
    from envs.continuous_constraints import _wall_boxes

    for x0, y0, x1, y1 in _wall_boxes(maze):
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                   facecolor="#c8ccd2", edgecolor="none", zorder=0))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def _find(maze: str, arm: str, seed: int | None) -> Path | None:
    """Locate one run's checkpoint.

    The seed filter matches the FULL exp-name prefix, not `f"__{arm}__{seed}__"`. Run dirs
    are `<env>__sr_<maze>_<arm>__<seed>__sr__<ts>`, so for the arm literally named "sr"
    the short form looks for "__sr__1__" and finds nothing -- the text there is
    "sr_hard_sr__1__sr__". That failure was silent: every maze simply reported "no
    checkpoints".
    """
    hits = sorted(glob.glob(f"runs/*sr_{maze}_{arm}__*__sr__*/model.pt"))
    if seed is not None:
        want = f"sr_{maze}_{arm}__{seed}__sr__"
        hits = [h for h in hits if want in h]
    return Path(hits[-1]) if hits else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maze", default="hard", choices=("easy", "medium", "hard"))
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--seed", type=int, default=None, help="training seed to visualise")
    ap.add_argument("--eval-seed", type=int, default=20_000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--grid", action="store_true",
                    help="one figure, mazes x arms -- the overview")
    ap.add_argument("--per-seed", action="store_true",
                    help="one figure, seeds x arms for --maze -- shows the seed spread")
    a = ap.parse_args()

    if a.grid:
        return plot_grid(a)
    if a.per_seed:
        return plot_per_seed(a)

    out = Path(a.out or f"figures/ppo_sr_trajectories_{a.maze}.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    from ppo_sr.mazes import DECOY_TIPS

    found = [(arm, _find(a.maze, arm, a.seed)) for arm in ARMS]
    found = [(arm, p) for arm, p in found if p is not None]
    if not found:
        raise SystemExit(f"no checkpoints for maze {a.maze}")

    fig, axes = plt.subplots(1, len(found), figsize=(4.0 * len(found), 3.6), squeeze=False)
    for ax, (arm, ckpt) in zip(axes[0], found):
        env, agent, rms, _cfg = _load(ckpt)
        draw_maze(ax, env.unwrapped.maze)
        n_ok = 0
        for i in range(a.episodes):
            xs, goal, ok = rollout(env, agent, rms, a.eval_seed + i)
            n_ok += ok
            ax.plot(xs[:, 0], xs[:, 1], lw=1.1, alpha=0.85,
                    color="#2e7d32" if ok else "#c62828", zorder=2)
            ax.plot(*xs[-1], "o", ms=3.5, color="#2e7d32" if ok else "#c62828", zorder=3)
        ax.plot(*xs[0], "s", ms=8, color="#1565c0", zorder=4, label="start")
        ax.plot(*goal, "*", ms=15, color="#f9a825", markeredgecolor="0.2", zorder=4,
                label="goal")
        if a.maze in DECOY_TIPS:
            tip = DECOY_TIPS[a.maze]
            ax.plot(*tip, "x", ms=9, color="0.25", mew=2, zorder=4)
            ax.annotate("decoy", tip, textcoords="offset points", xytext=(4, 7),
                        fontsize=8, color="0.25")
        ax.set_title(f"{LABEL[arm]}\n{n_ok}/{a.episodes} reached the goal", fontsize=9)
        env.close()
    axes[0][0].legend(loc="lower left", fontsize=7, frameon=False)
    fig.suptitle(f"Greedy rollouts on the {a.maze} maze "
                 f"(green = reached the goal, red = did not)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight")
    print(f"wrote {out}")

    sr_ckpt = _find(a.maze, "sr", a.seed)
    if sr_ckpt is not None:
        plot_siblings(sr_ckpt, a, out.with_name(out.stem + "_siblings.png"))


def _panel(ax, ckpt: Path, a, maze: str, seeds_note: str = "") -> tuple[int, int]:
    """Draw one (maze, arm) cell: the walls, N greedy rollouts, start, goal, decoy."""
    from ppo_sr.mazes import DECOY_TIPS

    env, agent, rms, _cfg = _load(ckpt)
    draw_maze(ax, env.unwrapped.maze)
    n_ok = 0
    xs = goal = None
    for i in range(a.episodes):
        xs, goal, ok = rollout(env, agent, rms, a.eval_seed + i)
        n_ok += ok
        ax.plot(xs[:, 0], xs[:, 1], lw=1.0, alpha=0.8,
                color="#2e7d32" if ok else "#c62828", zorder=2)
        ax.plot(*xs[-1], "o", ms=3, color="#2e7d32" if ok else "#c62828", zorder=3)
    ax.plot(*xs[0], "s", ms=7, color="#1565c0", zorder=4)
    ax.plot(*goal, "*", ms=14, color="#f9a825", markeredgecolor="0.2", zorder=4)
    if maze in DECOY_TIPS:
        ax.plot(*DECOY_TIPS[maze], "x", ms=8, color="0.25", mew=1.8, zorder=4)
    env.close()
    return n_ok, a.episodes


def plot_grid(a) -> None:
    """The overview: every maze against every arm, one greedy-rollout panel each."""
    mazes = ["easy", "medium", "hard"]
    out = Path(a.out or "figures/ppo_sr_maps_overview.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(mazes), len(ARMS),
                            figsize=(3.5 * len(ARMS), 2.9 * len(mazes)), squeeze=False)
    for r, maze in enumerate(mazes):
        for c, arm in enumerate(ARMS):
            ax = axes[r][c]
            ckpt = _find(maze, arm, a.seed)
            if ckpt is None:
                ax.text(0.5, 0.5, "no run", ha="center", va="center",
                        transform=ax.transAxes, color="0.5")
                ax.set_xticks([]); ax.set_yticks([])
                continue
            n_ok, n = _panel(ax, ckpt, a, maze)
            ax.set_title(f"{n_ok}/{n} reached the goal", fontsize=8.5,
                         color="#2e7d32" if n_ok == n else
                               ("#c62828" if n_ok == 0 else "#b26a00"))
            if r == 0:
                ax.annotate(LABEL[arm], xy=(0.5, 1.30), xycoords="axes fraction",
                            ha="center", fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(maze, fontsize=11, fontweight="bold")
    fig.suptitle("The same policy family on three mazes: greedy rollouts after 1.5M steps "
                 f"(seed {a.seed})\n"
                 "green = reached the goal, red = did not; x marks the decoy dead end",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight")
    print(f"wrote {out}")


def plot_per_seed(a) -> None:
    """Seeds down, arms across, for ONE maze.

    The single-seed figure necessarily shows one draw from a distribution, and on the hard
    maze that distribution is bimodal -- the Euclidean arms escape the decoy on some seeds
    and not others. Averaging that into one panel would hide the finding; this shows it.
    """
    maze = a.maze
    seeds = sorted({int(p.split("__")[-3]) for arm in ARMS
                    for p in glob.glob(f"runs/*sr_{maze}_{arm}__*__sr__*")})
    if not seeds:
        raise SystemExit(f"no runs for maze {maze}")
    out = Path(a.out or f"figures/ppo_sr_seeds_{maze}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(seeds), len(ARMS),
                            figsize=(3.2 * len(ARMS), 2.6 * len(seeds)), squeeze=False)
    for r, seed in enumerate(seeds):
        for c, arm in enumerate(ARMS):
            ax = axes[r][c]
            ckpt = _find(maze, arm, seed)
            if ckpt is None:
                ax.text(0.5, 0.5, "no run", ha="center", va="center",
                        transform=ax.transAxes, color="0.5")
                ax.set_xticks([]); ax.set_yticks([])
                continue
            n_ok, n = _panel(ax, ckpt, a, maze)
            ax.set_title(f"{n_ok}/{n}", fontsize=9,
                         color="#2e7d32" if n_ok == n else
                               ("#c62828" if n_ok == 0 else "#b26a00"))
            if r == 0:
                ax.annotate(LABEL[arm], xy=(0.5, 1.28), xycoords="axes fraction",
                            ha="center", fontsize=9.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"seed {seed}", fontsize=10, fontweight="bold")
    fig.suptitle(f"Every seed on the {maze} maze -- 12 greedy rollouts each\n"
                 "green = reached the goal, red = did not", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight")
    print(f"wrote {out}")


def plot_siblings(ckpt: Path, a, out: Path) -> None:
    """The SR mechanism itself: two rollouts from one (s0, g), their terminal states, and
    the anti-goal each is assigned. Sampled, not greedy -- siblings are defined by the
    policy's own action noise, so a deterministic policy has no siblings at all."""
    from ppo_sr.rewards import euclid

    env, agent, rms, _cfg = _load(ckpt)
    n = 4
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.4), squeeze=False)
    for k, ax in enumerate(axes[0]):
        seed = a.eval_seed + 500 + k
        draw_maze(ax, env.unwrapped.maze)
        xa, goal, _ = rollout(env, agent, rms, seed, deterministic=False)
        xb, _g, _ = rollout(env, agent, rms, seed, deterministic=False)
        d_a, d_b = euclid(xa[-1], goal), euclid(xb[-1], goal)
        closer, farther = ("A", "B") if d_a <= d_b else ("B", "A")
        ax.plot(xa[:, 0], xa[:, 1], lw=1.3, color="#1f77b4", label=f"sibling A (d={d_a:.2f})")
        ax.plot(xb[:, 0], xb[:, 1], lw=1.3, color="#9467bd", label=f"sibling B (d={d_b:.2f})")
        # Each sibling's terminal state IS the other's anti-goal -- one marker, two roles.
        ax.plot(*xa[-1], "o", ms=8, mfc="none", mew=2, color="#1f77b4")
        ax.plot(*xb[-1], "o", ms=8, mfc="none", mew=2, color="#9467bd")
        ax.annotate("$\\bar g$ for B", xa[-1], textcoords="offset points", xytext=(5, 6),
                    fontsize=7.5, color="#1f77b4")
        ax.annotate("$\\bar g$ for A", xb[-1], textcoords="offset points", xytext=(5, -12),
                    fontsize=7.5, color="#9467bd")
        ax.plot(*xa[0], "s", ms=8, color="#1565c0")
        ax.plot(*goal, "*", ms=15, color="#f9a825", markeredgecolor="0.2")
        ax.set_title(f"$\\rho$ = {euclid(xa[-1], xb[-1]):.2f};  "
                     f"closer = {closer}, farther = {farther}", fontsize=8.5)
        if k == 0:
            ax.legend(loc="lower left", fontsize=7, frameon=False)
    env.close()
    fig.suptitle("Sibling Rivalry: two rollouts from the same $(s_0, g)$, each using the "
                 "other's terminal state as its anti-goal $\\bar g$", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
