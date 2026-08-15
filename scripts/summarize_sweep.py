#!/usr/bin/env python
"""One table across every config in a sweep -- the cross-branch comparison.

Reads each run's `config.yaml` (what was asked for), `episodes.csv` (what the
learning curve did) and, when present, a sibling `eval.json` (what the final
greedy policy scores). Emits markdown and CSV.

    python scripts/summarize_sweep.py --manifest runs/sweep_1786...json
    python scripts/summarize_sweep.py --runs 'runs/GridNav-v0__ppo_c_*' --out table.md

The phantom-episode filter is imported from `plot_curves.py` rather than
reimplemented. It is load-bearing: 12.7% of v0 episode records are zero-length
artifacts of `AutoresetMode.SAME_STEP`, and including them moved the reported v0
return from 0.973 to 0.838 (RESULTS.md, "Reading the figures").
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import glob
import io
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_curves import _read_ours  # noqa: E402  -- shares the phantom filter

# Config fields worth showing next to the numbers. Nested keys use dots.
CONFIG_COLUMNS = [
    ("size", "env.size"),
    ("max_steps", "env.max_steps"),
    ("walls", "env.n_walls"),
    ("hazards", "env.n_hazards"),
    ("goal_k", "env.goal_move_every"),
    ("constraint", "env.constraint.kind"),
    ("violation", "env.constraint.violation"),
    ("bt", "env.constraint.backtrack_steps"),
    ("penalty", "env.constraint.penalty"),
    ("horizon", "env.constraint.lockout_horizon"),
    ("window", "env.obs_window"),
    ("stack", "frame_stack"),
    ("reward_mode", "reward_mode"),
]


def dig(d: dict, dotted: str):
    cur = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def tail_mean(steps: np.ndarray, values: np.ndarray, frac: float = 0.1) -> float:
    """Mean over the last `frac` of training -- the project's standard summary."""
    if len(steps) == 0:
        return float("nan")
    cutoff = steps.max() * (1.0 - frac)
    sel = values[steps >= cutoff]
    return float(np.mean(sel)) if len(sel) else float("nan")


def peak_explained_variance(run: Path) -> float:
    path = run / "updates.csv"
    if not path.exists():
        return float("nan")
    best = float("-inf")
    with path.open() as fh:
        for row in csv.DictReader(fh):
            try:
                ev = float(row["explained_variance"])
            except (KeyError, ValueError):
                continue
            if np.isfinite(ev):
                best = max(best, ev)
    return best if np.isfinite(best) else float("nan")


def is_complete(run: Path) -> bool:
    """Has training finished? A run dir exists from the first iteration onward.

    Without this check a summary silently mixes half-trained runs into the seed
    mean and reports them as if they were finished -- which looks exactly like a
    real result. `model.pt` (ours) / `model.zip` (SB3) is written once, at the end.
    """
    return (run / "model.pt").exists() or (run / "model.zip").exists()


def summarize_run(run: Path) -> dict | None:
    if not (run / "config.yaml").exists():
        return None
    cfg = yaml.safe_load((run / "config.yaml").read_text()) or {}
    row: dict = {
        "run": run.name,
        "config": cfg.get("exp_name", "?"),
        "env_id": cfg.get("env_id", "?"),
        "seed": cfg.get("seed", "?"),
        "steps": cfg.get("total_timesteps", "?"),
    }
    for label, dotted in CONFIG_COLUMNS:
        row[label] = dig(cfg, dotted)

    n_episodes = 0
    for metric, column in (("return", "episodic_return"), ("success", "is_success"), ("cost", "cost")):
        try:
            # `_read_ours` announces its phantom-episode drop on stdout, which is
            # right for plot_curves and noise here -- it would print once per
            # column per run. The count is still reported by `make plot`.
            with contextlib.redirect_stdout(io.StringIO()):
                steps, values = _read_ours(run, column)
        except Exception:
            steps, values = np.array([]), np.array([])
        n_episodes = max(n_episodes, len(steps))
        row[metric] = tail_mean(np.asarray(steps), np.asarray(values))
    row["ev_peak"] = peak_explained_variance(run)
    row["episodes"] = n_episodes

    # Both policies, always. On any config with a blocking constraint the greedy
    # policy livelocks -- it repeats one (state, action) pair ~40 times in a
    # 48-step episode, because env, bounce and argmax are all deterministic -- so
    # the sampling numbers are the meaningful ones. Reporting only one of the two
    # would be reporting the wrong one half the time. See RESULTS_CONSTRAINTS.md §3.
    for prefix, name in (("g", "eval.json"), ("s", "eval_sampling.json")):
        path = run / name
        if not path.exists():
            continue
        ev = json.loads(path.read_text())
        row[f"{prefix}_return"] = ev.get("mean_return")
        row[f"{prefix}_success"] = ev.get("success_rate")
        row[f"{prefix}_cost"] = ev.get("mean_cost")
        row[f"{prefix}_opt"] = ev.get("optimality_ratio")
    return row


def fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return "" if not np.isfinite(v) else f"{v:.4g}"
    return str(v)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default="", help="a runs/sweep_*.json written by sweep.py")
    p.add_argument("--runs", nargs="*", default=[], help="run-dir globs, as an alternative")
    p.add_argument("--out", default="", help="write markdown here (default: stdout only)")
    p.add_argument("--csv", default="", help="also write a CSV here")
    p.add_argument("--title", default="Sweep summary")
    p.add_argument("--group", action="store_true", help="also print a per-config mean over seeds")
    p.add_argument("--include-running", action="store_true",
                   help="include runs that have not finished training (default: skip them)")
    args = p.parse_args(argv)

    run_dirs: list[Path] = []
    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text())
        run_dirs += [Path(r["run_dir"]) for r in manifest["runs"] if r.get("run_dir")]
    for pattern in args.runs:
        run_dirs += [Path(h) for h in sorted(glob.glob(pattern))]
    if not run_dirs:
        raise SystemExit("no runs found; pass --manifest or --runs")

    run_dirs = list(dict.fromkeys(run_dirs))
    if not args.include_running:
        running = [d for d in run_dirs if not is_complete(Path(d))]
        if running:
            print(
                f"skipping {len(running)} run(s) still training "
                f"(no model.pt yet); pass --include-running to include them:",
                file=sys.stderr,
            )
            for d in running[:8]:
                print(f"  {Path(d).name}", file=sys.stderr)
        run_dirs = [d for d in run_dirs if is_complete(Path(d))]

    rows = [r for r in (summarize_run(Path(d)) for d in run_dirs) if r]
    if not rows:
        raise SystemExit("no completed run directory matched")

    # Drop config columns that are None or constant across the whole sweep --
    # a table of twenty identical columns hides the two that vary.
    varying = []
    for label, _ in CONFIG_COLUMNS:
        vals = {fmt(r.get(label)) for r in rows}
        if vals != {""} and len(vals) > 1:
            varying.append(label)

    headers = (
        ["config", "seed"]
        + varying
        + ["return", "success", "cost", "ev_peak", "episodes"]
        + [
            c
            for c in ("g_success", "g_cost", "g_opt", "s_success", "s_cost", "s_opt")
            if any(c in r for r in rows)
        ]
    )
    rows.sort(key=lambda r: (str(r["config"]), r["seed"]))

    lines = [f"# {args.title}", "", f"{len(rows)} runs.", ""]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        lines.append("| " + " | ".join(fmt(r.get(h)) for h in headers) + " |")

    if args.group:
        lines += ["", "## Mean over seeds", ""]
        metrics = ["return", "success", "cost", "ev_peak", "g_success", "g_cost", "g_opt", "s_success", "s_cost", "s_opt"]
        metrics = [m for m in metrics if any(m in r for r in rows)]
        head = ["config", "n"] + varying + metrics
        lines.append("| " + " | ".join(head) + " |")
        lines.append("|" + "|".join(["---"] * len(head)) + "|")
        by_config: dict[str, list[dict]] = {}
        for r in rows:
            by_config.setdefault(str(r["config"]), []).append(r)
        for name, group in sorted(by_config.items()):
            cells = [name, str(len(group))] + [fmt(group[0].get(v)) for v in varying]
            for m in metrics:
                vals = [r[m] for r in group if isinstance(r.get(m), (int, float)) and np.isfinite(r[m])]
                cells.append(f"{np.mean(vals):.4g}" if vals else "")
            lines.append("| " + " | ".join(cells) + " |")

    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
        print(f"\nwrote {args.out}", file=sys.stderr)
    if args.csv:
        with Path(args.csv).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["run"] + headers, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.csv}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
