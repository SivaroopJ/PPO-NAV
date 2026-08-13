#!/usr/bin/env python
"""Evaluate every checkpoint at every setting of one env axis.

`RESULTS.md` §3 asked the two right questions about the moving goal -- how does
performance degrade as the movement rate rises, and does a static-trained policy
transfer zero-shot -- and answered them with three hand-run evaluations. This
runs the whole matrix.

    python scripts/transfer_matrix.py \
        --checkpoints 'runs/GridNav-v0__ppo_dg_*__1__*/model.pt' \
        --axis env.goal_move_every --values 0 1 2 3 \
        --out RESULTS_DYNAMIC_GOAL_transfer.md

Why this is legal, and where it stops being legal
-------------------------------------------------
Observation dimension is `2 * size**2` (plus any extra planes), so it is fixed
within a grid size and a checkpoint loads fine across goal speeds. It is NOT
fixed across sizes -- `RESULTS.md` §6 -- so never sweep `env.size` here; the load
would fail with a shape mismatch rather than produce a misleading number.

`scripts/eval.py::_explicit_env_overrides` already arranges that only env fields
typed on the command line override the checkpoint's stored config, which is
exactly the semantics a transfer matrix needs: change one axis, inherit the rest.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "bin" / "python"

CHILD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "CUDA_VISIBLE_DEVICES": "",
    "PYTHONHASHSEED": "0",
}

RUN_RE = re.compile(r"GridNav-v0__(?P<exp>.+?)__(?P<seed>\d+)__\d+$")


def label_of(checkpoint: Path) -> tuple[str, str]:
    m = RUN_RE.search(checkpoint.parent.name)
    return (m.group("exp"), m.group("seed")) if m else (checkpoint.parent.name, "?")


def evaluate(checkpoint: Path, axis: str, value: str, episodes: int, seed: int) -> dict | None:
    out = checkpoint.parent / f"transfer_{axis.replace('.', '_')}_{value}.json"
    flag = "--" + axis.replace("_", "-")
    cmd = [
        str(PY), str(ROOT / "scripts" / "eval.py"),
        "--policy", "checkpoint", "--checkpoint", str(checkpoint),
        "--episodes", str(episodes), "--seed", str(seed),
        "--deterministic", "--torch-threads", "1", "--quiet",
        "--out-json", str(out), flag, str(value),
    ]
    env = dict(os.environ)
    env.update(CHILD_ENV)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-4:]
        print(f"  FAILED {checkpoint.parent.name} @ {axis}={value}", flush=True)
        for line in tail:
            print(f"         {line}", flush=True)
        return None
    result = json.loads(out.read_text())
    exp, seed_s = label_of(checkpoint)
    print(
        f"  {exp:22s} seed {seed_s} @ {axis}={value:<3s} "
        f"return={result['mean_return']:+.4f} success={result['success_rate']:.3f}"
        + (f" opt={result['optimality_ratio']:+.4f}" if "optimality_ratio" in result else ""),
        flush=True,
    )
    return {"exp": exp, "seed": seed_s, "value": str(value), **result}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoints", nargs="+", required=True, help="model.pt globs")
    p.add_argument("--axis", default="env.goal_move_every", help="an --env.* field to sweep")
    p.add_argument("--values", nargs="+", required=True)
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--metric", default="optimality_ratio",
                   choices=["optimality_ratio", "mean_return", "success_rate", "mean_cost"])
    p.add_argument("--jobs", type=int, default=0)
    p.add_argument("--out", default="")
    p.add_argument("--random-baseline", action="store_true",
                   help="also measure a random policy at each value")
    args = p.parse_args(argv)

    if args.axis.endswith("size"):
        raise SystemExit(
            "refusing to sweep env.size: the observation is 2*size**2, so a "
            "checkpoint cannot load into a different size at all (RESULTS.md §6)"
        )

    checkpoints: list[Path] = []
    for pattern in args.checkpoints:
        checkpoints += [Path(h) for h in sorted(glob.glob(pattern))]
    checkpoints = list(dict.fromkeys(checkpoints))
    if not checkpoints:
        raise SystemExit("no checkpoint matched")

    tasks = [(c, v) for c in checkpoints for v in args.values]
    n_jobs = args.jobs or max(1, min(14, os.cpu_count() or 2))
    print(f"{len(checkpoints)} checkpoints x {len(args.values)} values = {len(tasks)} evals", flush=True)

    with ThreadPoolExecutor(max_workers=n_jobs) as pool:
        rows = [r for r in pool.map(
            lambda t: evaluate(t[0], args.axis, t[1], args.episodes, args.seed), tasks
        ) if r]

    # train-setting x eval-setting matrix, averaged over seeds
    cells: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        if args.metric in r:
            cells[(r["exp"], r["value"])].append(float(r[args.metric]))
    exps = sorted({r["exp"] for r in rows})

    header = f"| trained on \\ evaluated at | {' | '.join(str(v) for v in args.values)} |"
    lines = [
        f"# Transfer matrix: {args.metric} against `{args.axis}`",
        "",
        f"{args.episodes} episodes, greedy, seed {args.seed}; mean over "
        f"{len({r['seed'] for r in rows})} training seeds.",
        "",
        header,
        "|" + "|".join(["---"] * (len(args.values) + 1)) + "|",
    ]
    for exp in exps:
        cells_row = []
        for v in args.values:
            vals = cells.get((exp, str(v)), [])
            cells_row.append(f"{sum(vals) / len(vals):+.4f}" if vals else "—")
        lines.append(f"| `{exp}` | " + " | ".join(cells_row) + " |")

    text = "\n".join(lines)
    print("\n" + text)
    if args.out:
        Path(args.out).write_text(text + "\n")
        print(f"\nwrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
