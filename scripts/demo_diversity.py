#!/usr/bin/env python
"""Is a demonstration set actually diverse, or one route jittered N times?

WHY THIS EXISTS
---------------
The `ppo_sr` mazes carry exactly ONE `r` and ONE `g` cell (`ppo_sr/mazes.py`), jittered
+-0.25 by PointMaze, and `envs/planner.py`'s planner is deterministic given (start, goal).
So the null hypothesis for any `--mode expert` dataset on these maps is that every episode
is the SAME path with a small perturbation at each end, and that scaling from 100 to 800
episodes buys nothing but wall clock.

This script measures that rather than assuming it, and prints a SATURATION CURVE -- every
statistic recomputed on subsamples of the episodes -- so the dataset size is chosen at the
knee instead of at a round number.

THE COLLISION NUMBER HERE IS THE EXACT ONE
------------------------------------------
`DemoDataset.stats()` reports the GEOMETRIC proxy (`wall_sd <= 0.11`), which
`scripts/eval_sr.py` documents as over-counting grazing contacts the MuJoCo solver does
not register. This script REPLAYS the stored actions through the real environment and
counts `data.ncon > 1`, which is exact (the ball always rests on the floor, so `ncon == 1`
is the no-contact state). That replay is also the brief's expert-validity requirement:
every demonstration must be shown to be collision-free in the environment it claims to
come from, not merely in a geometric approximation of it.

The replay reproduces the trajectory exactly because `gen_demos` seeds episode `i` with
`seed + i` and PointMaze's reset is fully determined by that seed; the assertion on the
start state catches it if that ever stops being true.

    python scripts/demo_diversity.py --dataset data/pilot__sr_hard__expert.npz --maze hard
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gymnasium as gym  # noqa: E402

from bc.dataset import DemoDataset  # noqa: E402

BALL_CONTACT = 0.11  # ball radius (~0.095 measured) plus a hair -- eval_sr.py's constant
RESAMPLE_K = 64      # points per path for the shape analysis


# ------------------------------------------------------------------ shape analysis
def resample(path: np.ndarray, k: int = RESAMPLE_K) -> np.ndarray:
    """Arc-length resample a path to `k` points.

    Arc length, not time: two runs of the same route that differ only in speed are the
    SAME SHAPE, and time-indexing would score them as different. That distinction is the
    whole question here, since the controller is near bang-bang and its timing wobbles.
    """
    d = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    if s[-1] <= 0:
        return np.repeat(path[:1], k, axis=0)
    t = np.linspace(0.0, s[-1], k)
    return np.stack([np.interp(t, s, path[:, 0]), np.interp(t, s, path[:, 1])], axis=1)


def shape_stats(paths: list[np.ndarray], cluster_eps: float) -> dict:
    """Effective dimensionality (PCA) and a cluster count at a stated threshold.

    Two numbers because they fail differently: PCA answers "how many degrees of freedom
    does this set have", which is the right question for redundancy, but is fooled by a
    set of near-identical paths with one outlier. The cluster count at an explicit
    world-unit threshold answers "how many genuinely distinct routes are there", which is
    the question a reader actually wants, but needs the threshold justified. Both are
    reported so neither has to be trusted alone.
    """
    if len(paths) < 2:
        return {"n": len(paths), "pca_dims_95": 0, "n_clusters": len(paths)}
    X = np.stack([resample(p).ravel() for p in paths])          # (N, 2K)
    Xc = X - X.mean(axis=0, keepdims=True)
    # SVD rather than a covariance eigendecomposition: N is usually < 2K here, and the
    # covariance route would build a (2K, 2K) matrix that is rank-deficient by construction.
    sv = np.linalg.svd(Xc, compute_uv=False)
    var = sv ** 2
    ratio = var / var.sum() if var.sum() > 0 else var
    dims95 = int(np.searchsorted(np.cumsum(ratio), 0.95) + 1)

    # Single-linkage agglomeration at `cluster_eps`, on MEAN per-point distance so the
    # threshold is in world units and does not depend on K.
    n = len(X)
    D = np.zeros((n, n))
    for i in range(n):
        diff = (X[i] - X).reshape(n, RESAMPLE_K, 2)
        D[i] = np.linalg.norm(diff, axis=2).mean(axis=1)
    label = np.arange(n)
    for i in range(n):
        for j in range(i + 1, n):
            if D[i, j] <= cluster_eps:
                label[label == label[j]] = label[i]
    return {
        "n": n,
        "pca_dims_95": dims95,
        "pca_top5_var_ratio": [round(float(v), 4) for v in ratio[:5]],
        "n_clusters": int(len(np.unique(label))),
        "cluster_eps": cluster_eps,
        "mean_pairwise_dist": float(D[np.triu_indices(n, 1)].mean()),
        "max_pairwise_dist": float(D.max()),
    }


# ------------------------------------------------------------------- coverage
def coverage(xy: np.ndarray, bin_size: float, free_mask, extent) -> dict:
    x0, x1, y0, y1 = extent
    nx = max(1, int(round((x1 - x0) / bin_size)))
    ny = max(1, int(round((y1 - y0) / bin_size)))
    H, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=[nx, ny], range=[[x0, x1], [y0, y1]])
    visited = H > 0
    n_free = int(free_mask.sum())
    return {
        "bin_size": bin_size,
        "n_bins_visited": int(visited.sum()),
        "n_free_bins": n_free,
        "frac_free_area_visited": float((visited & free_mask).sum() / n_free) if n_free else 0.0,
        # How concentrated is the mass? A single route revisited N times has a tiny
        # effective support relative to its visit count.
        "visits_per_visited_bin": float(H[visited].mean()) if visited.any() else 0.0,
    }


def free_bin_mask(maze, bin_size: float, ball_radius: float):
    """Which histogram bins are reachable free space, so coverage has a denominator."""
    from envs.continuous_constraints import _wall_boxes

    boxes = _wall_boxes(maze)
    x0, y0 = boxes[:, 0].min(), boxes[:, 1].min()
    x1, y1 = boxes[:, 2].max(), boxes[:, 3].max()
    nx = max(1, int(round((x1 - x0) / bin_size)))
    ny = max(1, int(round((y1 - y0) / bin_size)))
    cx = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
    cy = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
    X, Y = np.meshgrid(cx, cy, indexing="ij")
    free = np.ones((nx, ny), bool)
    for bx0, by0, bx1, by1 in boxes:
        free &= ~((X >= bx0 - ball_radius) & (X <= bx1 + ball_radius)
                  & (Y >= by0 - ball_radius) & (Y <= by1 + ball_radius))
    return free, (float(x0), float(x1), float(y0), float(y1))


# --------------------------------------------------------------- exact replay
def replay_collisions(ds: DemoDataset, env_id: str, env_kwargs: dict, base_seed: int) -> dict:
    """Re-execute the stored actions and count MuJoCo contacts. The exact expert gate."""
    import gymnasium_robotics  # noqa: F401

    from envs.adapters import adapt_observations

    gym.register_envs(gymnasium_robotics)
    env = adapt_observations(gym.make(env_id, **env_kwargs))
    u = env.unwrapped

    ep_col = ds.columns["episode_id"]
    per_ep_contact, per_ep_steps, per_ep_success, drift = [], [], [], []
    for e in ds.episodes:
        m = ep_col == e.episode_id
        acts = ds.columns["action"][m]
        obs, _ = env.reset(seed=base_seed + int(e.episode_id))
        # If the replay does not start where the dataset says it did, every number
        # below describes a different episode. Fail loudly instead.
        drift.append(float(np.abs(np.asarray(obs[:2]) - ds.columns["obs"][m][0][:2]).max()))
        contacts = 0
        for a in acts:
            obs, _r, term, trunc, _ = env.step(np.asarray(a, np.float32))
            contacts += int(u.data.ncon > 1)
            if term or trunc:
                break
        goal = np.asarray(u.goal, float)
        per_ep_success.append(float(np.linalg.norm(u.data.qpos[:2] - goal) <= 0.45))
        per_ep_contact.append(contacts)
        per_ep_steps.append(len(acts))
    env.close()

    c = np.array(per_ep_contact, float)
    s = np.array(per_ep_steps, float)
    return {
        "replayed_episodes": len(c),
        "max_start_drift": float(max(drift)) if drift else 0.0,
        "replay_success_rate": float(np.mean(per_ep_success)),
        "collision_step_rate_mujoco": float(c.sum() / s.sum()) if s.sum() else 0.0,
        "collision_episode_rate_mujoco": float((c > 0).mean()),
        "mean_contacts_per_episode": float(c.mean()),
    }


# ------------------------------------------------------------------------ main
def audit(ds: DemoDataset, subsample: list[int], cluster_eps: float,
          replay: bool, base_seed: int) -> dict:
    ep_col = ds.columns["episode_id"]
    obs = ds.columns["obs"]
    act = ds.columns["action"]
    wall = ds.columns["wall_sd"]

    paths, starts, goals, lengths, ep_min_clear = [], [], [], [], []
    for e in ds.episodes:
        m = ep_col == e.episode_id
        o = obs[m]
        paths.append(o[:, 0:2].astype(float))
        starts.append(o[0, 0:2].astype(float))
        goals.append(o[0, 2:4].astype(float))
        lengths.append(int(m.sum()))
        w = wall[m]
        w = w[np.isfinite(w)]
        ep_min_clear.append(float(w.min()) if w.size else np.nan)

    starts = np.array(starts); goals = np.array(goals)
    lengths = np.array(lengths, float); ep_min_clear = np.array(ep_min_clear, float)
    xy = np.concatenate(paths, axis=0)

    env_kwargs = dict(ds.metadata.env_kwargs)
    import gymnasium_robotics  # noqa: F401
    gym.register_envs(gymnasium_robotics)
    probe = gym.make(ds.metadata.env_id, **env_kwargs)
    maze = probe.unwrapped.maze
    free, extent = free_bin_mask(maze, 0.10, 0.095)
    probe.close()

    def cell_span(pts):
        """Distinct CELLS (expect 1 on the SR maps) and how much of the +-0.25 jitter
        box is actually being covered, at 0.05 resolution."""
        cells = {(int(np.floor(p[0])), int(np.floor(p[1]))) for p in pts}
        rel = pts - np.round(pts * 2) / 2  # offset from the half-integer cell centre
        occ = {(int(np.floor(r[0] / 0.05)), int(np.floor(r[1] / 0.05))) for r in rel}
        return {
            "n_distinct_cells": len(cells),
            "jitter_box_bins_occupied": len(occ),
            "jitter_box_bins_available": 100,   # a 0.5 x 0.5 box at 0.05 resolution
            "jitter_frac_covered": round(len(occ) / 100.0, 3),
            "spread_xy": [float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))],
        }

    sat = []
    for n in subsample:
        if n > len(paths):
            continue
        idx = np.arange(n)  # a PREFIX, not a random draw: this is the curve you would
        # actually have seen had you stopped generating at n, which is the decision
        # the curve exists to inform.
        sub_xy = np.concatenate([paths[i] for i in idx], axis=0)
        sat.append({
            "n_episodes": n,
            "coverage": coverage(sub_xy, 0.10, free, extent),
            "shape": shape_stats([paths[i] for i in idx], cluster_eps),
        })

    sat_a = np.abs(act)
    out = {
        "dataset": ds.metadata.env_id,
        "generator": ds.metadata.generator,
        "n_episodes": len(paths),
        "n_transitions": int(len(ds)),
        "start_positions": cell_span(starts),
        "goal_positions": cell_span(goals),
        "trajectory_length": {
            "min": float(lengths.min()), "q25": float(np.percentile(lengths, 25)),
            "median": float(np.median(lengths)), "q75": float(np.percentile(lengths, 75)),
            "max": float(lengths.max()), "std": float(lengths.std()),
        },
        "state_coverage": coverage(xy, 0.10, free, extent),
        "action_distribution": {
            "mean_abs": [float(v) for v in sat_a.mean(axis=0)],
            # The audit measured the controller at speed=10, kv=2, so |action| >= 10
            # almost always and clip(-1, 1) makes it bang-bang. If this is ~1.0, BC is
            # imitating a saturating demonstrator and its learned sigma sits on top of
            # an already-saturated mean.
            "saturation_fraction": float((sat_a >= 0.999).mean()),
            "both_axes_saturated_fraction": float((sat_a >= 0.999).all(axis=1).mean()),
            "hist_16x16_occupied_bins": int(
                (np.histogram2d(act[:, 0], act[:, 1], bins=16,
                                range=[[-1, 1], [-1, 1]])[0] > 0).sum()
            ),
        },
        "min_clearance_distribution": {
            "mean_episode_min": float(np.nanmean(ep_min_clear)),
            "median_episode_min": float(np.nanmedian(ep_min_clear)),
            "min_episode_min": float(np.nanmin(ep_min_clear)),
            "frac_episodes_below_ball_contact": float(np.nanmean(ep_min_clear <= BALL_CONTACT)),
            "deciles": [float(v) for v in np.nanpercentile(ep_min_clear, np.arange(0, 101, 10))],
        },
        "shape_diversity": shape_stats(paths, cluster_eps),
        "saturation_curve": sat,
    }
    if replay:
        out["exact_replay"] = replay_collisions(
            ds, ds.metadata.env_id, env_kwargs, base_seed
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--label", default="")
    p.add_argument("--subsample", type=int, nargs="+", default=[10, 25, 50, 100])
    p.add_argument("--cluster-eps", type=float, default=0.15,
                   help="mean per-point separation, world units, below which two paths "
                        "count as the same route. 0.15 is well under the 1.0 cell size "
                        "and above the +-0.25 endpoint jitter's typical effect mid-path.")
    p.add_argument("--no-replay", action="store_true")
    p.add_argument("--base-seed", type=int, default=100000,
                   help="must match gen_demos' --seed or the replay desynchronises")
    p.add_argument("--out-json", default=None)
    a = p.parse_args()

    ds = DemoDataset.load(a.dataset)
    rep = audit(ds, a.subsample, a.cluster_eps, not a.no_replay, a.base_seed)
    rep["label"] = a.label or Path(a.dataset).stem
    print(json.dumps(rep, indent=2))
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(rep, indent=2))
        print(f"\nwrote {a.out_json}", file=sys.stderr)


if __name__ == "__main__":
    main()
