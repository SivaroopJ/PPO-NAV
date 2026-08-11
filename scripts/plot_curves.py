"""The deliverable figure: your PPO vs SB3 vs random, mean +/- std over seeds.

    python scripts/plot_curves.py \
        --runs 'runs/GridNav-v0__ppo__*' \
        --runs 'runs/sb3__GridNav-v0__*' \
        --baseline-json runs/random_baseline.json \
        --out figures/gridnav_ppo_vs_sb3.png

Each --runs glob is one METHOD; the label is inferred from the run-name prefix.
Repeat it per method. Seeds within a glob are aggregated.

Two deliberate choices:

1. Reads CSV, never tfevents. `EventAccumulator` silently downsamples once a tag
   passes ~1000 scalars, which is unacceptable for the figure that IS the
   deliverable. Both sources already emit CSV.

2. Bins both sources onto a common step grid and takes the bin mean. This is
   where a fair comparison is won or lost: SB3's `rollout/ep_rew_mean` is
   already a rolling mean over the last 100 episodes, while our episodes.csv is
   one raw row per episode. Plotting them as-is makes ours look dramatically
   noisier for reasons that have nothing to do with the algorithm. Binning
   equalises the smoothing.
"""

from __future__ import annotations

import csv
import glob
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tyro  # noqa: E402

METRIC_COLUMNS = {
    "return": ("episodic_return", "rollout/ep_rew_mean", "episodic return"),
    "length": ("episodic_length", "rollout/ep_len_mean", "episode length"),
    "success": ("is_success", None, "success rate"),
    "cost": ("cost", None, "episode cost"),
}


@dataclass
class PlotArgs:
    runs: tuple[str, ...] = ()
    """glob per method, repeatable: --runs 'runs/A__*' --runs 'runs/B__*'"""
    labels: tuple[str, ...] = ()
    """optional explicit labels, one per --runs (default: inferred)"""
    baseline_json: str | None = None
    out: str = "figures/curves.png"
    metric: str = "return"
    bin: int = 5000
    """step width of each aggregation bin"""
    dpi: int = 160
    title: str | None = None


def _read_ours(run: Path, column: str) -> tuple[np.ndarray, np.ndarray] | None:
    path = run / "episodes.csv"
    if not path.exists():
        return None
    steps, values, dropped = [], [], 0
    with open(path) as fh:
        for row in csv.DictReader(fh):
            if column not in row:
                return None
            # Phantom filter, for CSVs written before the fix in ppo/utils.py.
            # A record with episodic_length == 0 is not an episode; averaging
            # ~13% of them into a curve cost GridNav-v0 0.13 return. See
            # RESULTS_EXPLAINED.md V.3. Runs logged after the fix have none, so
            # this is a no-op on new data and a repair on old data.
            if float(row.get("episodic_length", 1)) == 0:
                dropped += 1
                continue
            steps.append(float(row["global_step"]))
            values.append(float(row[column]))
    if dropped:
        print(f"  {run.name}: dropped {dropped} phantom zero-length episodes")
    return (np.array(steps), np.array(values)) if steps else None


def _read_sb3(run: Path, column: str | None) -> tuple[np.ndarray, np.ndarray] | None:
    path = run / "progress.csv"
    if not path.exists() or column is None:
        return None
    steps, values = [], []
    with open(path) as fh:
        for row in csv.DictReader(fh):
            raw = row.get(column, "")
            step = row.get("time/total_timesteps", "")
            if raw not in ("", None) and step not in ("", None):
                steps.append(float(step))
                values.append(float(raw))
    return (np.array(steps), np.array(values)) if steps else None


def load_run(run: Path, metric: str):
    ours_col, sb3_col, _ = METRIC_COLUMNS[metric]
    return _read_ours(run, ours_col) or _read_sb3(run, sb3_col)


def bin_curve(steps, values, edges) -> np.ndarray:
    """Mean of `values` within each [edges[i], edges[i+1]) bin; NaN when empty."""
    idx = np.digitize(steps, edges) - 1
    out = np.full(len(edges) - 1, np.nan)
    valid = (idx >= 0) & (idx < len(out))
    if valid.any():
        counts = np.bincount(idx[valid], minlength=len(out))
        sums = np.bincount(idx[valid], weights=values[valid], minlength=len(out))
        nonempty = counts > 0
        out[nonempty] = sums[nonempty] / counts[nonempty]
    return out


def main(args: PlotArgs) -> None:
    if not args.runs:
        raise SystemExit("pass at least one --runs GLOB")

    methods = []
    for i, pattern in enumerate(args.runs):
        runs = [Path(p) for p in sorted(glob.glob(pattern)) if Path(p).is_dir()]
        curves = [c for c in (load_run(r, args.metric) for r in runs) if c is not None]
        if not curves:
            print(f"warning: no usable runs for {pattern!r} (metric={args.metric}) -- skipped")
            continue
        label = (
            args.labels[i]
            if i < len(args.labels)
            else runs[0].name.split("__")[0] + ("" if runs[0].name.startswith("sb3") else " (ours)")
        )
        methods.append((label, curves))

    if not methods:
        raise SystemExit("nothing to plot")

    max_step = max(c[0].max() for _, curves in methods for c in curves)
    edges = np.arange(0, max_step + args.bin, args.bin)
    centers = (edges[:-1] + edges[1:]) / 2

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for label, curves in methods:
        binned = np.vstack([bin_curve(s, v, edges) for s, v in curves])
        with np.errstate(invalid="ignore"):
            mean = np.nanmean(binned, axis=0)
            std = np.nanstd(binned, axis=0)
        ok = ~np.isnan(mean)
        line, = ax.plot(centers[ok], mean[ok], label=f"{label} (n={len(curves)})", lw=1.8)
        if len(curves) > 1:
            ax.fill_between(
                centers[ok], (mean - std)[ok], (mean + std)[ok],
                alpha=0.18, color=line.get_color(), lw=0,
            )

    if args.baseline_json and Path(args.baseline_json).exists():
        base = json.loads(Path(args.baseline_json).read_text())
        key = {"return": "mean_return", "success": "success_rate",
               "cost": "mean_cost", "length": "mean_length"}[args.metric]
        if base.get(key) is not None:
            ax.axhline(base[key], ls="--", c="grey", lw=1.2,
                       label=f"random policy ({base[key]:.3f})")
        if args.metric == "return" and base.get("oracle_mean_return"):
            ax.axhline(base["oracle_mean_return"], ls=":", c="darkgreen", lw=1.2,
                       label=f"shortest-path oracle ({base['oracle_mean_return']:.3f})")

    ax.set_xlabel("environment steps")
    ax.set_ylabel(METRIC_COLUMNS[args.metric][2])
    ax.set_title(args.title or f"GridNav-v0 — {METRIC_COLUMNS[args.metric][2]}")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(tyro.cli(PlotArgs))
