#!/usr/bin/env python
"""Measure the sibling-separation distribution, so `sr.epsilon` is set from data.

WHY THIS EXISTS
---------------
`epsilon` is Algorithm 1's inclusion threshold: the closer sibling tau_c enters the
buffer only if `d(s_T^c, s_T^f) < epsilon` (or tau_c reached the goal). It is in WORLD
UNITS, and its entire job is to be comparable to the typical sibling separation rho on
the map being trained on.

The paper's point-maze value is 5.0, on a 10x10 maze. Transplanting it here would be a
mistake in a way that produces no error and no obvious symptom: if epsilon sits far above
the rho distribution, tau_c is accepted every time, the filtering that distinguishes SR
from naive shaping is switched OFF, and the arm degenerates into "distance shaping plus an
anti-goal repulsion term" -- i.e. into a slightly different version of the baseline it is
supposed to beat. Too far below and only the WORSE sibling is ever trained on, which is a
different algorithm again. Trott et al. appendix C makes the same point from the other
direction: low epsilon over-explores, high epsilon under-explores.

So: measure rho, set epsilon near its median, and watch `sr/accept_rate_c` during
training -- pinned at 0.0 or 1.0 means the algorithm has degenerated, and that is a
reportable finding either way.

    python scripts/sr_calibrate.py --maze hard --pairs 64
    python scripts/sr_calibrate.py --maze hard --checkpoint runs/<run>/model.pt

Reads only; writes nothing but stdout.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ppo_sr.collect import PairedEpisodeCollector, make_sr_vector_env  # noqa: E402
from ppo_sr.config import parse_sr_args  # noqa: E402
from ppo_sr.core import SRActorCritic  # noqa: E402
from ppo_sr.rewards import euclid  # noqa: E402

PCTS = [5, 10, 25, 50, 75, 90, 95]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maze", default="hard", choices=("easy", "medium", "hard"))
    ap.add_argument("--config", default=None, help="override the config path")
    ap.add_argument("--pairs", type=int, default=64, help="sibling pairs to sample")
    ap.add_argument("--checkpoint", default=None,
                    help="a trained ActorCritic to sample from; default is a fresh init")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg = a.config or f"configs/ppo_sr/sr_{a.maze}_sr.yaml"
    args = parse_sr_args(["--config", cfg, "--seed", str(a.seed)])
    envs = make_sr_vector_env(args, "calibrate")
    obs_dim = int(np.prod(envs.single_observation_space.shape))
    n_act = envs.single_action_space.shape[0]
    agent = SRActorCritic(obs_dim, n_act, continuous=True, use_anti_goal=args.sr.use_anti_goal)
    if a.checkpoint:
        ck = torch.load(a.checkpoint, weights_only=False)
        agent.ac.load_state_dict(ck["state_dict"])
        print(f"policy: {a.checkpoint} @ {ck.get('global_step')} steps")
    else:
        print("policy: fresh random initialisation")

    col = PairedEpisodeCollector(envs, args, torch.device("cpu"))
    rho, d_goal, succ = [], [], []
    done = 0
    while done < a.pairs:
        eps, _ = col.collect(agent)
        by_pair: dict[int, list] = {}
        for e in eps:
            by_pair.setdefault(e.pair_index, []).append(e)
        for members in by_pair.values():
            x, y = members
            rho.append(euclid(x.terminal(), y.terminal()))
            d_goal.extend([euclid(x.terminal(), x.goal), euclid(y.terminal(), y.goal)])
            succ.extend([x.success, y.success])
            done += 1
    envs.close()

    rho = np.asarray(rho)
    d_goal = np.asarray(d_goal)
    print(f"\nmaze={a.maze}  pairs={len(rho)}  success_rate={np.mean(succ):.3f}")
    print("  rho = d(s_T^a, s_T^b), the quantity epsilon is compared against:")
    for p, v in zip(PCTS, np.percentile(rho, PCTS)):
        print(f"      p{p:<3d} {v:7.3f}")
    print(f"      mean {rho.mean():7.3f}   max {rho.max():7.3f}")
    print("  d(s_T, g):")
    for p, v in zip(PCTS, np.percentile(d_goal, PCTS)):
        print(f"      p{p:<3d} {v:7.3f}")
    print("\n  accept rate for tau_c at candidate epsilon "
          "(the goal-reached clause is ignored here):")
    for e in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, float("inf")):
        print(f"      epsilon={e:<5} -> {np.mean(rho < e):.3f}")
    print(f"\n  suggested sr.epsilon = {np.median(rho):.2f}  (the rho median: the rule "
          "then binds on about half the pairs and can move in both directions as the "
          "policy changes)")


if __name__ == "__main__":
    main()
