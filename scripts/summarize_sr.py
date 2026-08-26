#!/usr/bin/env python
"""Aggregate the PPO-SR grid into the markdown tables `docs/ppo_sr_results.md` needs.

Reads the `eval_sr.json` sidecar in each run dir (written by `scripts/eval_sr.py`) for the
end-of-training metrics, and `sr.csv` for the sample-efficiency and cost columns. Reports
mean +- population std ACROSS SEEDS, which is the project's convention.

    python scripts/summarize_sr.py                       # the arm table
    python scripts/summarize_sr.py --ablations           # the epsilon / critic ablations
    python scripts/summarize_sr.py --out MD_files/x.md
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ARMS = ["euclid_dense", "geodesic_progress", "euclid_terminal", "sr"]
LABEL = {
    "euclid_dense": "PPO + Euclidean (dense)",
    "geodesic_progress": "PPO + Geodesic (progress)",
    "euclid_terminal": "PPO + Euclidean (terminal)",
    "sr": "**PPO + Sibling Rivalry**",
}


def _ms(v: np.ndarray, fmt: str = "{:.3f}") -> str:
    if v.size == 0:
        return "--"
    return f"{fmt.format(v.mean())} ± {fmt.format(v.std())}"


def _steps_to(run: Path, thresh: float) -> float:
    """Environment steps until the training success rate first reaches `thresh`. The
    sample-efficiency column; `inf` when it never does."""
    p = run / "sr.csv"
    if not p.exists():
        return float("inf")
    with open(p) as f:
        for row in csv.DictReader(f):
            if row["success_rate"] not in ("", "nan") and float(row["success_rate"]) >= thresh:
                return float(row["global_step"])
    return float("inf")


def _iter_seconds(run: Path) -> tuple[float, float, float]:
    """Mean per-iteration collect / reward / update seconds -- the computational-overhead
    columns. Read from sr.csv, so they include the geodesic lookups and SR's relabeling."""
    p = run / "sr.csv"
    if not p.exists():
        return (float("nan"),) * 3
    c, r, u = [], [], []
    with open(p) as f:
        for row in csv.DictReader(f):
            c.append(float(row["collect_seconds"]))
            r.append(float(row["reward_seconds"]))
            u.append(float(row["update_seconds"]))
    return float(np.mean(c)), float(np.mean(r)), float(np.mean(u))


def collect(exp: str) -> list[dict]:
    out = []
    if exp.startswith("__bc__"):
        # BC consumed zero environment steps, so it has no `sr.csv` and no
        # sample-efficiency numbers -- `_steps_to` correctly returns inf and the
        # column prints "never", which is the honest rendering of "it never trained".
        maze = exp[len("__bc__"):]
        for d in sorted(glob.glob(f"runs/bcsr__{maze}__s*")):
            p = Path(d) / "eval_sr.json"
            if not p.exists():
                continue
            rec = json.loads(p.read_text())
            rec["_run"] = Path(d)
            rec["_steps_to_50"] = rec["_steps_to_90"] = float("inf")
            rec["_collect_s"] = rec["_reward_s"] = rec["_update_s"] = 0.0
            out.append(rec)
        return out
    for d in sorted(glob.glob(f"runs/*__{exp}__*__sr__*")):
        run = Path(d)
        p = run / "eval_sr.json"
        if not p.exists():
            continue
        rec = json.loads(p.read_text())
        rec["_run"] = run
        rec["_steps_to_50"] = _steps_to(run, 0.5)
        rec["_steps_to_90"] = _steps_to(run, 0.9)
        rec["_collect_s"], rec["_reward_s"], rec["_update_s"] = _iter_seconds(run)
        out.append(rec)
    return out


COLS = [
    ("Success", "success_rate", "{:.3f}"),
    ("Collision (step)", "mean_collision_step_rate", "{:.3f}"),
    ("Collision (ep)", "mean_collision_ep_rate", "{:.3f}"),
    # Min clearance is reported alongside the collision RATES because a rate is a
    # threshold crossing and therefore blind above the threshold: two policies that
    # never touch a wall can still differ by a factor of three in how close they come,
    # and that margin is what a demonstration prior is supposed to buy. Absent from
    # runs evaluated before the column existed, hence the `.get` in `_ms_key`.
    ("Min clearance", "mean_min_clearance", "{:.3f}"),
    ("Return", "mean_return", "{:.3f}"),
    ("Length", "mean_length", "{:.1f}"),
    ("Final dist", "mean_final_distance", "{:.3f}"),
    ("Path len", "mean_path_length", "{:.2f}"),
]


def table(rows: list[tuple[str, str]], title: str) -> str:
    """`rows` is a list of (display label, exp_name)."""
    head = "| Method | n | " + " | ".join(c[0] for c in COLS) + " | Steps to 50% | Steps to 90% |"
    sep = "|" + "---|" * (len(COLS) + 4)
    lines = [f"### {title}", "", head, sep]
    for label, exp in rows:
        recs = collect(exp)
        if not recs:
            lines.append(f"| {label} | 0 | " + " | ".join(["--"] * (len(COLS) + 2)) + " |")
            continue
        cells = []
        for _n, k, fmt in COLS:
            v = [r[k] for r in recs if k in r]
            cells.append(_ms(np.array(v), fmt) if v else "--")
        for key in ("_steps_to_50", "_steps_to_90"):
            v = np.array([r[key] for r in recs])
            n_ok = int(np.isfinite(v).sum())
            cells.append(
                "never" if n_ok == 0
                else f"{np.mean(v[np.isfinite(v)]) / 1000:.0f}k"
                     + (f" ({n_ok}/{len(v)})" if n_ok < len(v) else "")
            )
        lines.append(f"| {label} | {len(recs)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cost_table(rows: list[tuple[str, str]]) -> str:
    lines = ["### Computational cost (mean seconds per training iteration)", "",
             "| Method | n | collect | reward | update | total |", "|---|---|---|---|---|---|"]
    for label, exp in rows:
        recs = collect(exp)
        if not recs:
            continue
        c = np.array([r["_collect_s"] for r in recs])
        r_ = np.array([r["_reward_s"] for r in recs])
        u = np.array([r["_update_s"] for r in recs])
        lines.append(
            f"| {label} | {len(recs)} | {c.mean():.3f} | {r_.mean():.3f} | {u.mean():.3f} | "
            f"{(c + r_ + u).mean():.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ablations", action="store_true")
    ap.add_argument("--bc", action="store_true",
                    help="Section A: the five-method BC comparison on medium and hard")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    chunks = []
    if a.bc:
        # SECTION A -- SAME OBSERVATION (8 dims: pos, goal, pos again, velocity).
        # PPO and PPO-SR are the FROZEN runs from the sibling-rivalry study, reused
        # rather than retrained: `bcsr_*` differs from `sr_*` in `init_from` alone, so
        # the scratch arms still describe the current code (pinned by
        # tests/test_ppo_sr_bc.py). BC itself is not an RL run and has no run dir of
        # this shape, so it is collected separately from its own checkpoints.
        for maze in ("medium", "hard"):
            rows = [
                ("PPO", f"sr_{maze}_euclid_dense"),
                ("PPO-SR", f"sr_{maze}_sr"),
                ("BC only (0 env steps)", f"__bc__{maze}"),
                ("BC -> PPO", f"bcsr_{maze}_euclid_dense"),
                ("**BC -> PPO-SR**", f"bcsr_{maze}_sr"),
            ]
            chunks.append(table(rows, f"Section A -- {maze} maze (8-d observation)"))
    elif a.ablations:
        rows = [
            ("SR, epsilon = 2.25 (measured, default)", "sr_hard_sr"),
            ("SR, epsilon = 0 (never accept tau_c)", "abl_eps0"),
            ("SR, epsilon = 5.0 (the paper's value)", "abl_eps5"),
            ("SR, epsilon = inf (filtering off)", "abl_epsinf"),
            ("SR, goal-only critic V(s, g)", "abl_noag"),
        ]
        chunks.append(table(rows, "Sibling Rivalry ablations (hard maze)"))
    else:
        for maze in ("easy", "medium", "hard"):
            rows = [(LABEL[arm], f"sr_{maze}_{arm}") for arm in ARMS]
            chunks.append(table(rows, f"{maze} maze"))
        chunks.append(cost_table([(LABEL[a_], f"sr_hard_{a_}") for a_ in ARMS]))

    text = "\n\n".join(chunks) + "\n"
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
        print(f"wrote {a.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
