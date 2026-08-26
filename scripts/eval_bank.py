#!/usr/bin/env python
"""Evaluate a Track B checkpoint on a whole SPLIT of the maze bank.

`scripts/eval_sr.py` scores a checkpoint on the single layout recorded in its own `args`,
which is right for Track A and wrong here: a Track B policy is trained across 18 maps and
the number that matters is its success on the **6 it has never seen**. So this loops the
split, forces each map through `--config`-style env_kwargs override, and aggregates.

Two aggregates are reported and they answer different questions:
  per-maze   -- is the mean carried by two easy maps or spread across all six?
  per-tier   -- does the method hold up on the mazes that actually contain a decoy?

The tier and trap ratio come from `ppo_sr.test_mazes`, which recorded them at generation
time from the maze geometry, not from any policy's behaviour on it.

    python scripts/eval_bank.py --runs 'runs/*obs_sr*' --split test --episodes 500
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ppo_sr.test_mazes import HORIZON, TIER, TRAP, maze_map, split  # noqa: E402


def evaluate_on_split(checkpoint: Path, names: list[str], episodes: int, seed: int,
                      deterministic: bool = True) -> dict:
    from scripts.eval_sr import evaluate as _eval_one   # noqa: F401

    rows = {}
    for name in names:
        rows[name] = _eval_one(checkpoint, episodes, seed,
                               deterministic=deterministic,
                               env_kwargs_override={
                                   "continuing_task": False,
                                   "max_episode_steps": HORIZON,
                                   "maze_map": maze_map(name),
                               })
    def agg(key, subset):
        v = [rows[n][key] for n in subset if key in rows[n]]
        return (float(np.mean(v)), float(np.std(v))) if v else (float("nan"),) * 2

    out = {"checkpoint": str(checkpoint), "episodes": episodes, "eval_seed": seed,
           "maps": names, "per_map": rows}
    keys = ["success_rate", "mean_collision_step_rate", "mean_collision_ep_rate",
            "mean_min_clearance", "mean_length", "mean_path_length"]
    for k in keys:
        m, s = agg(k, names)
        out[f"all__{k}"] = m
        out[f"all__{k}__mapstd"] = s
    for tier in ("easy", "medium", "hard"):
        sub = [n for n in names if TIER[n] == tier]
        if not sub:
            continue
        for k in keys:
            out[f"{tier}__{k}"] = agg(k, sub)[0]
        out[f"{tier}__n_maps"] = len(sub)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--runs", default=None)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sampling", action="store_true")
    ap.add_argument("--out-name", default=None)
    a = ap.parse_args()

    names = split(a.split)
    targets = []
    if a.checkpoint:
        targets.append(Path(a.checkpoint))
    if a.runs:
        targets += [Path(d) / "model.pt" for d in sorted(glob.glob(a.runs))]
    if not targets:
        ap.error("pass --checkpoint or --runs")

    out_name = a.out_name or f"eval_bank_{a.split}.json"
    print(f"{a.split} split: {len(names)} maps, "
          f"{ {t: sum(TIER[n] == t for n in names) for t in ('easy','medium','hard')} }")
    for ck in targets:
        if not ck.exists():
            print(f"skip (no checkpoint): {ck}")
            continue
        res = evaluate_on_split(ck, names, a.episodes, a.seed,
                                deterministic=not a.sampling)
        (ck.parent / out_name).write_text(json.dumps(res, indent=1))
        print(f"{ck.parent.name[:56]:<56} "
              f"succ {res['all__success_rate']:.3f}  "
              f"coll_step {res['all__mean_collision_step_rate']:.3f}  "
              f"coll_ep {res['all__mean_collision_ep_rate']:.3f}  "
              f"minclr {res['all__mean_min_clearance']:.3f}  "
              f"(hard-tier succ {res.get('hard__success_rate', float('nan')):.3f})")


if __name__ == "__main__":
    main()
