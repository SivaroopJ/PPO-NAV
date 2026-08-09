"""Assert that a TensorBoard run actually logged what you think it logged.

This exists because of a specific failure: cleanrl's `ppo.py` on gymnasium 1.3
silently logs no `charts/episodic_return` at all. The run still produces losses,
learning rate and SPS, so it looks healthy -- but the only chart that matters is
absent. See reference/README.md.

Usage:
    python scripts/check_run.py --pattern 'runs/CartPole-v1__ppo_cleanrl_ref__*' \
                               --require charts/episodic_return --min-last 400
"""

from __future__ import annotations

import argparse
import glob
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def summarize(run_dir: str) -> dict[str, dict[str, float]]:
    """Return {tag: {n, first, last, max, mean_last_10pct}} for every scalar tag."""
    acc = EventAccumulator(run_dir)
    acc.Reload()
    out: dict[str, dict[str, float]] = {}
    for tag in acc.Tags()["scalars"]:
        events = acc.Scalars(tag)
        values = [e.value for e in events]
        tail = values[max(1, len(values) * 9 // 10) :] or values
        out[tag] = {
            "n": len(values),
            "first": values[0],
            "last": values[-1],
            "max": max(values),
            "mean_last_10pct": sum(tail) / len(tail),
        }
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pattern", required=True, help="glob for run directories")
    p.add_argument(
        "--require",
        action="append",
        default=[],
        help="tag that must exist (repeatable)",
    )
    p.add_argument(
        "--min-last",
        type=float,
        default=None,
        help="mean of the last 10%% of the FIRST --require tag must be >= this",
    )
    p.add_argument("--all", action="store_true", help="check every match, not just the newest")
    args = p.parse_args()

    runs = sorted(glob.glob(args.pattern))
    if not runs:
        print(f"FAIL: no runs match {args.pattern!r}", file=sys.stderr)
        return 1
    targets = runs if args.all else runs[-1:]

    failed = False
    for run in targets:
        stats = summarize(run)
        print(f"\n{run}")
        if not stats:
            print("  FAIL: no scalar tags at all (did the run crash before the first flush?)")
            failed = True
            continue
        width = max(len(t) for t in stats)
        for tag, s in sorted(stats.items()):
            print(
                f"  {tag:<{width}}  n={s['n']:<5} first={s['first']:>10.4g} "
                f"last={s['last']:>10.4g} max={s['max']:>10.4g}"
            )

        for tag in args.require:
            if tag not in stats:
                print(f"  FAIL: required tag {tag!r} is MISSING")
                print(f"        present tags: {sorted(stats)}")
                failed = True
        if args.min_last is not None and args.require:
            tag = args.require[0]
            if tag in stats:
                got = stats[tag]["mean_last_10pct"]
                ok = got >= args.min_last
                print(
                    f"  {'PASS' if ok else 'FAIL'}: {tag} mean over last 10% = "
                    f"{got:.2f} (need >= {args.min_last})"
                )
                failed |= not ok

    print("\n" + ("FAILED" if failed else "OK"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
