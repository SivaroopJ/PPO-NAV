#!/usr/bin/env python
"""Run a config x seed grid across a pool of training processes.

Why a process pool and not a GPU
--------------------------------
Verified on this machine: torch 2.13.0+cu130 compiles for sm_75 and above, the
Tesla K80s are sm_37, and the driver reports CUDA 11.4. `GPU_NOTES.md` separately
measured the tensor math at ~9% of wall clock. The bottleneck is Python
env-stepping, which does not parallelise inside a process but parallelises
perfectly across them. 16 cores at the project's 2-thread pin is 7 concurrent
jobs, which turns an 8-hour serial sweep into about an hour and a quarter.

Every child inherits exactly the Makefile's environment. The thread pin MUST be
an environment variable rather than `torch.set_num_threads`, because OpenMP reads
`OMP_NUM_THREADS` at torch import time -- by the time Python runs it is too late.

    python scripts/sweep.py --configs 'configs/gridnav_c_*.yaml' --seeds 1 2 3
    python scripts/sweep.py --configs 'configs/gridnav_c_*.yaml' --dry-run
    python scripts/sweep.py --configs '...' --skip-existing      # resume

Writes `runs/sweep_<unix_ts>.json` mapping (config, seed) -> run dir, so
`summarize_sweep.py` never has to guess from globs.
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

# Byte-for-byte the Makefile's exported environment (Makefile:12-22).
CHILD_ENV = {
    "OMP_NUM_THREADS": "{threads}",
    "MKL_NUM_THREADS": "{threads}",
    "OPENBLAS_NUM_THREADS": "{threads}",
    "NUMEXPR_NUM_THREADS": "{threads}",
    "CUDA_VISIBLE_DEVICES": "",
    "PYTHONHASHSEED": "0",
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", nargs="+", required=True, help="YAML paths or globs")
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--jobs", type=int, default=0, help="0 = min(7, nproc // threads)")
    p.add_argument("--threads", type=int, default=2, help="threads per job; must match the config")
    p.add_argument("--nice", type=int, default=10)
    p.add_argument("--trainer", default="ppo.train", help="module to run, or 'sb3' for the oracle")
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra args passed through")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--skip-existing", action="store_true", help="skip (config, seed) already in runs/")
    p.add_argument("--out", default="", help="manifest path (default runs/sweep_<ts>.json)")
    return p.parse_args(argv)


def expand(patterns: list[str]) -> list[Path]:
    """Globs first, then plain paths; de-duplicated, sorted, existence-checked."""
    out: list[Path] = []
    for pattern in patterns:
        hits = sorted(glob.glob(pattern))
        if not hits:
            if not Path(pattern).exists():
                raise SystemExit(f"no config matches {pattern!r}")
            hits = [pattern]
        for h in hits:
            path = Path(h)
            if path not in out:
                out.append(path)
    return out


def exp_name_of(config: Path) -> str:
    """The `exp_name` a config resolves to -- needed to predict the run dir glob."""
    import yaml

    raw = yaml.safe_load(config.read_text()) or {}
    return raw.get("exp_name", "ppo")


def env_id_of(config: Path) -> str:
    import yaml

    raw = yaml.safe_load(config.read_text()) or {}
    return raw.get("env_id", "GridNav-v0")


def existing_run(config: Path, seed: int, sb3: bool) -> Path | None:
    """The newest matching run dir, or None. Mirrors ppo/train.py's naming."""
    env_id, exp = env_id_of(config), exp_name_of(config)
    pattern = f"sb3__{env_id}__{seed}__*" if sb3 else f"{env_id}__{exp}__{seed}__*"
    hits = sorted(glob.glob(str(ROOT / "runs" / pattern)))
    return Path(hits[-1]) if hits else None


def build_command(config: Path, seed: int, args) -> list[str]:
    nice = ["nice", "-n", str(args.nice)]
    if args.trainer == "sb3":
        head = [str(PY), str(ROOT / "scripts" / "train_sb3.py")]
    else:
        head = [str(PY), "-m", args.trainer]
    return nice + head + ["--config", str(config), "--seed", str(seed)] + list(args.extra)


def child_env(threads: int) -> dict[str, str]:
    env = dict(os.environ)
    env.update({k: v.format(threads=threads) for k, v in CHILD_ENV.items()})
    return env


def run_one(job: dict, args) -> dict:
    """Run one training process to completion, capturing its tail for triage."""
    started = time.time()
    proc = subprocess.run(
        job["cmd"],
        cwd=str(ROOT),
        env=child_env(args.threads),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    job["seconds"] = round(time.time() - started, 1)
    job["returncode"] = proc.returncode
    # ppo/train.py's last line is "done: runs/<dir>  (N episodes)".
    job["run_dir"] = ""
    for line in reversed(proc.stdout.strip().splitlines()):
        if line.startswith("done: "):
            job["run_dir"] = line.split()[1]
            break
    if proc.returncode != 0:
        job["tail"] = proc.stdout.strip().splitlines()[-25:]
        print(f"  FAILED  {job['config']} seed {job['seed']} (rc={proc.returncode})", flush=True)
        for line in job["tail"][-8:]:
            print(f"          {line}", flush=True)
    else:
        print(
            f"  done    {job['config']} seed {job['seed']}  "
            f"{job['seconds'] / 60:.1f} min  -> {job['run_dir'] or '?'}",
            flush=True,
        )
    return job


def main(argv=None) -> int:
    args = parse_args(argv)
    configs = expand(args.configs)
    sb3 = args.trainer == "sb3"

    jobs = []
    skipped = []
    for config in configs:
        for seed in args.seeds:
            if args.skip_existing and (prev := existing_run(config, seed, sb3)) is not None:
                skipped.append({"config": str(config), "seed": seed, "run_dir": str(prev)})
                continue
            jobs.append(
                {"config": str(config), "seed": seed, "cmd": build_command(config, seed, args)}
            )

    n_jobs = args.jobs or max(1, min(7, (os.cpu_count() or 2) // max(args.threads, 1)))
    total_min = None
    print(f"sweep: {len(configs)} configs x {len(args.seeds)} seeds = {len(jobs)} runs", flush=True)
    if skipped:
        print(f"       {len(skipped)} skipped (already in runs/)", flush=True)
    print(f"       {n_jobs} concurrent, {args.threads} threads each", flush=True)

    if args.dry_run:
        for job in jobs:
            print("  " + " ".join(job["cmd"]))
        return 0

    started = time.time()
    with ThreadPoolExecutor(max_workers=n_jobs) as pool:
        # Threads, not processes: each worker only waits on a subprocess, so the
        # GIL is irrelevant and the pool stays trivially interruptible.
        results = list(pool.map(lambda j: run_one(j, args), jobs))
    total_min = (time.time() - started) / 60

    failed = [r for r in results if r["returncode"] != 0]
    manifest = {
        "created": int(time.time()),
        "configs": [str(c) for c in configs],
        "seeds": args.seeds,
        "trainer": args.trainer,
        "wall_clock_min": round(total_min, 1),
        "runs": [{k: v for k, v in r.items() if k != "cmd"} for r in results] + skipped,
    }
    out = Path(args.out) if args.out else ROOT / "runs" / f"sweep_{int(time.time())}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2))

    print(f"\nsweep finished in {total_min:.1f} min; manifest {out}")
    if failed:
        print(f"{len(failed)} of {len(jobs)} runs FAILED:")
        for r in failed:
            print(f"  {r['config']} seed {r['seed']}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
