#!/usr/bin/env python
"""Evaluate every run in a sweep, greedy AND sampling, in parallel.

Why both policies
-----------------
`RESULTS.md` §3 found that on the hazards config the SAMPLING policy scores
higher than the greedy one (57% vs 45% success). `RESULTS_POINTMAZE.md` §4 found
the same inversion. The reading is blunt: when exploration noise is load-bearing
for task completion, the policy has not learned to complete the task. That
diagnostic only exists if both numbers are measured, so this script always
measures both.

Writes `eval.json` (greedy) and `eval_sampling.json` next to each `model.pt`,
which is where `summarize_sweep.py` looks for them.

    python scripts/eval_sweep.py --runs 'runs/GridNav-v0__ppo_c_*'
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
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


def one_eval(run: Path, episodes: int, seed: int, greedy: bool) -> dict:
    out = run / ("eval.json" if greedy else "eval_sampling.json")
    cmd = [
        str(PY), str(ROOT / "scripts" / "eval.py"),
        "--policy", "checkpoint",
        "--checkpoint", str(run / "model.pt"),
        "--episodes", str(episodes),
        "--seed", str(seed),
        "--torch-threads", "1",
        "--out-json", str(out),
        "--quiet",
    ]
    if greedy:
        cmd.append("--deterministic")
    env = dict(os.environ)
    env.update(CHILD_ENV)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    tag = "greedy " if greedy else "sample "
    if proc.returncode != 0:
        print(f"  FAILED {tag}{run.name}", flush=True)
        for line in proc.stdout.strip().splitlines()[-6:] + proc.stderr.strip().splitlines()[-6:]:
            print(f"         {line}", flush=True)
        return {"run": run.name, "greedy": greedy, "ok": False}
    result = json.loads(out.read_text())
    print(
        f"  {tag}{run.name:52s} return={result['mean_return']:+.4f} "
        f"success={result['success_rate']:.3f} cost={result['mean_cost']:.3f}"
        + (f" opt={result['optimality_ratio']:+.3f}" if "optimality_ratio" in result else ""),
        flush=True,
    )
    return {"run": run.name, "greedy": greedy, "ok": True, **result}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="run-dir globs")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=0, help="0 = min(14, nproc)")
    p.add_argument("--greedy-only", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args(argv)

    runs: list[Path] = []
    for pattern in args.runs:
        runs += [Path(h) for h in sorted(glob.glob(pattern)) if (Path(h) / "model.pt").exists()]
    runs = list(dict.fromkeys(runs))
    if not runs:
        raise SystemExit("no run directory with a model.pt matched")

    tasks = []
    for run in runs:
        for greedy in (True,) if args.greedy_only else (True, False):
            out = run / ("eval.json" if greedy else "eval_sampling.json")
            if args.skip_existing and out.exists():
                continue
            tasks.append((run, greedy))

    n_jobs = args.jobs or max(1, min(14, os.cpu_count() or 2))
    print(f"evaluating {len(runs)} runs, {len(tasks)} evals, {n_jobs} concurrent", flush=True)
    started = time.time()
    with ThreadPoolExecutor(max_workers=n_jobs) as pool:
        results = list(pool.map(lambda t: one_eval(t[0], args.episodes, args.seed, t[1]), tasks))
    print(f"done in {(time.time() - started) / 60:.1f} min")
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
