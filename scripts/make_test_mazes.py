#!/usr/bin/env python
"""Generate and VALIDATE the Track B maze bank -> ppo_sr/test_mazes.py.

WHY NOT RANDOM WALLS
--------------------
Sprinkling walls at a target density produces mazes that are varied in a statistical sense
and boring in the sense that matters: almost all of them are "walk roughly toward the goal,
sidestep twice". The effect this project measures is a LOCAL OPTIMUM OF THE DISTANCE
REWARD -- an agent maximising -d(s_T, g) parks in a dead end whose tip is near the goal in
straight-line terms and far from it in geodesic terms. That is a property of the
(start, goal) PAIR and of specific topology (corridors, spirals, bottlenecks), not of wall
density. A bank without it cannot discriminate PPO from PPO-SR, and the comparison silently
stops being a comparison.

So the bank is built from eight STRUCTURAL FAMILIES, each generating a different kind of
difficulty, and every candidate is then measured rather than assumed:

    comb        parallel corridors joined at one end -- the `hard` family, strongest decoys
    pillars     scattered one-cell obstacles -- the `medium` family, weaving, weak traps
    spiral      inward spiral: monotone approach is always wrong
    rooms       partitions with narrow doorways -- bottlenecks plus dead rooms
    serpentine  forced S; the goal is behind you for most of the route
    perfect     DFS-carved perfect maze: exactly one route, many dead ends
    braided     perfect maze with some walls knocked out: multiple routes, choice matters
    bottleneck  two open halls joined by one gap -- pure funnel, no decoy

THE TRAP RATIO, DEFINED OPERATIONALLY
-------------------------------------
For a (start, goal) pair, walk the free-cell graph greedily downhill in STRAIGHT-LINE
distance to the goal. If that walk reaches the goal, the pair has no trap (ratio 1.0). If it
halts at a cell with no strictly-closer free neighbour, that cell is a decoy tip and

    trap_ratio = geodesic(tip, goal) / euclid(tip, goal)

which is exactly "how much worse than it looks is this dead end". `ppo_sr/mazes.py` quotes
1.6x for its medium map and 5.3x for its hard one, computed the same way by hand.

WHY MULTIPLE START/GOAL CELLS, AND WHY NOT UNIFORMLY
----------------------------------------------------
Track A's mazes carry one `r` and one `g` so the local optimum is not averaged away. That
buys sharpness and costs all diversity: the entire task variation is a 0.5 x 0.5 jitter box
at each end, which is why a Track A policy cannot generalise and why its BC is memorisation.

Track B needs diversity, but sampling start/goal uniformly over every free cell would throw
the decoy structure away -- most pairs in most mazes have no trap. So each maze gets several
`r` and several `g` cells, CHOSEN to maximise the fraction of pairs whose trap ratio clears
a threshold, and the per-pair ratios are recorded so results can be stratified by them.
Diversity and discrimination, rather than one at the cost of the other.

EVERY MAZE IS VALIDATED IN THE REAL ENVIRONMENT
-----------------------------------------------
Reachability on the cell graph is necessary and not sufficient: the ball has radius 0.1 and
the planner refuses gaps it cannot fit through. So every accepted maze is replayed with the
actual `PlannerPolicy` in the actual MuJoCo env over every (start, goal) pair, and is
rejected unless the planner reaches the goal with ZERO `data.ncon > 1` contacts on every
one. A bank whose expert cannot solve it collision-free is not a benchmark, it is noise.

    python scripts/make_test_mazes.py --target 30 --seed 0
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

WALL, FREE = 1, 0
NB4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
NB8 = NB4 + ((1, 1), (1, -1), (-1, 1), (-1, -1))


# ============================================================== structural families
def _blank(h, w):
    g = np.full((h, w), FREE, dtype=int)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = WALL
    return g


def fam_comb(rng, h, w):
    """Parallel corridors joined at one column. The `hard` topology, generalised: the
    number of corridors, the joining column and which corridor holds the goal all vary."""
    g = _blank(h, w)
    join = rng.choice([1, w - 2])
    for r in range(2, h - 1, 2):
        g[r, 1:w - 1] = WALL
        g[r, join] = FREE
    return g


def fam_pillars(rng, h, w):
    """Scattered one-cell obstacles. Weaving through narrow gaps, weak traps."""
    g = _blank(h, w)
    for r in range(2, h - 1, 2):
        for c in range(2, w - 1, 2):
            if rng.random() < 0.75:
                g[r, c] = WALL
    return g


def fam_spiral(rng, h, w):
    """Inward spiral: every monotone approach to the centre is wrong somewhere."""
    g = _blank(h, w)
    top, bot, left, right = 1, h - 2, 1, w - 2
    step = 0
    while bot - top > 2 and right - left > 2:
        if step % 2 == 0:
            g[top + 1, left:right] = WALL
            g[top + 1, right - 1] = FREE
            top += 2
        else:
            g[top:bot, right - 1] = WALL
            g[bot - 1, right - 1] = FREE
            right -= 2
        step += 1
    return g


def fam_rooms(rng, h, w):
    """Partitions with narrow doorways: bottlenecks, plus rooms that are dead ends."""
    g = _blank(h, w)
    for c in range(3, w - 2, 3):
        g[1:h - 1, c] = WALL
        g[rng.integers(1, h - 1), c] = FREE
    if h >= 7:
        r = h // 2
        g[r, 1:w - 1] = WALL
        for c in range(1, w - 1, 3):
            g[r, min(c + rng.integers(0, 3), w - 2)] = FREE
    return g


def fam_serpentine(rng, h, w):
    """Forced S. For most of the route the goal is behind the agent."""
    g = _blank(h, w)
    flip = bool(rng.integers(0, 2))
    for i, r in enumerate(range(2, h - 1, 2)):
        g[r, 1:w - 1] = WALL
        g[r, (1 if (i % 2 == 0) != flip else w - 2)] = FREE
    return g


def _carve(rng, h, w, braid=0.0):
    """DFS-carved perfect maze on odd cells; `braid` knocks out that fraction of dead
    ends, turning the single route into several."""
    g = np.full((h, w), WALL, dtype=int)
    r0 = 1 if h > 2 else 0
    c0 = 1 if w > 2 else 0
    stack = [(r0, c0)]
    g[r0, c0] = FREE
    while stack:
        r, c = stack[-1]
        opts = [(r + dr, c + dc) for dr, dc in ((2, 0), (-2, 0), (0, 2), (0, -2))
                if 1 <= r + dr < h - 1 and 1 <= c + dc < w - 1 and g[r + dr, c + dc] == WALL]
        if not opts:
            stack.pop()
            continue
        nr, nc = opts[rng.integers(len(opts))]
        g[(r + nr) // 2, (c + nc) // 2] = FREE
        g[nr, nc] = FREE
        stack.append((nr, nc))
    if braid > 0:
        dead = [(r, c) for r in range(1, h - 1) for c in range(1, w - 1)
                if g[r, c] == FREE
                and sum(g[r + dr, c + dc] == FREE for dr, dc in NB4) == 1]
        rng.shuffle(dead)
        for r, c in dead[:int(len(dead) * braid)]:
            cand = [(r + dr, c + dc) for dr, dc in NB4
                    if 1 <= r + dr < h - 1 and 1 <= c + dc < w - 1 and g[r + dr, c + dc] == WALL]
            if cand:
                rr, cc = cand[rng.integers(len(cand))]
                g[rr, cc] = FREE
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = WALL
    return g


def fam_perfect(rng, h, w):
    return _carve(rng, h, w, braid=0.0)


def fam_braided(rng, h, w):
    return _carve(rng, h, w, braid=float(rng.uniform(0.35, 0.7)))


def fam_bottleneck(rng, h, w):
    """Two open halls joined by a single gap. No decoy -- a pure funnel, and the control
    for 'is the effect about traps or just about walls'."""
    g = _blank(h, w)
    c = w // 2
    g[1:h - 1, c] = WALL
    g[rng.integers(1, h - 1), c] = FREE
    return g


FAMILIES = {
    "comb": fam_comb, "pillars": fam_pillars, "spiral": fam_spiral, "rooms": fam_rooms,
    "serpentine": fam_serpentine, "perfect": fam_perfect, "braided": fam_braided,
    "bottleneck": fam_bottleneck,
}


# ================================================================= graph measurements
def free_cells(g):
    return [(r, c) for r in range(g.shape[0]) for c in range(g.shape[1]) if g[r, c] == FREE]


def _passable(g, r, c):
    return 0 <= r < g.shape[0] and 0 <= c < g.shape[1] and g[r, c] == FREE


def geodesic_field(g, src):
    """8-connected Dijkstra on the cell graph, diagonals costing sqrt(2).

    Diagonal moves are only allowed when BOTH orthogonal neighbours are free -- otherwise
    the field would let a path squeeze through a corner the ball physically cannot, and the
    trap ratios computed from it would describe a maze that does not exist.
    """
    INF = float("inf")
    d = np.full(g.shape, INF)
    d[src] = 0.0
    pq = [(0.0, src)]
    while pq:
        dist, (r, c) = heapq.heappop(pq)
        if dist > d[r, c]:
            continue
        for dr, dc in NB8:
            nr, nc = r + dr, c + dc
            if not _passable(g, nr, nc):
                continue
            if dr and dc and not (_passable(g, r + dr, c) and _passable(g, r, c + dc)):
                continue
            step = np.hypot(dr, dc)
            if dist + step < d[nr, nc]:
                d[nr, nc] = dist + step
                heapq.heappush(pq, (dist + step, (nr, nc)))
    return d


def connected(g):
    fc = free_cells(g)
    if not fc:
        return False
    seen = {fc[0]}
    q = deque([fc[0]])
    while q:
        r, c = q.popleft()
        for dr, dc in NB4:
            if _passable(g, r + dr, c + dc) and (r + dr, c + dc) not in seen:
                seen.add((r + dr, c + dc))
                q.append((r + dr, c + dc))
    return len(seen) == len(fc)


def trap_ratio(g, start, goal, gfield):
    """Greedy straight-line descent; where it halts, how much worse is the real route.

    Returns (ratio, tip). ratio 1.0 means the greedy walk reached the goal, i.e. no trap.
    """
    cur = start
    seen = {cur}
    for _ in range(g.size):
        if cur == goal:
            return 1.0, None
        d0 = np.hypot(cur[0] - goal[0], cur[1] - goal[1])
        best, bd = None, d0
        for dr, dc in NB8:
            nr, nc = cur[0] + dr, cur[1] + dc
            if not _passable(g, nr, nc) or (nr, nc) in seen:
                continue
            if dr and dc and not (_passable(g, cur[0] + dr, cur[1])
                                  and _passable(g, cur[0], cur[1] + dc)):
                continue
            dn = np.hypot(nr - goal[0], nc - goal[1])
            if dn < bd - 1e-12:
                best, bd = (nr, nc), dn
        if best is None:
            break
        cur = best
        seen.add(cur)
    if cur == goal:
        return 1.0, None
    e = np.hypot(cur[0] - goal[0], cur[1] - goal[1])
    gd = gfield[cur]
    if not np.isfinite(gd) or e < 1e-9:
        return 1.0, None
    return float(gd / e), cur


# ============================================================== start / goal selection
def pick_pairs(g, rng, n_r=4, n_g=4, min_trap=1.3, min_sep=3.0):
    """Choose `r` and `g` cells so that as many pairs as possible are trapped.

    Greedy rather than exhaustive: the number of (subset, subset) choices is astronomical
    and the objective is a soft one -- we want many trapped pairs, not the maximum.
    """
    fc = free_cells(g)
    if len(fc) < n_r + n_g + 2:
        return None
    fields = {c: geodesic_field(g, c) for c in fc}

    scored = []
    for s in fc:
        for t in fc:
            if s == t:
                continue
            if np.hypot(s[0] - t[0], s[1] - t[1]) < min_sep:
                continue
            if not np.isfinite(fields[t][s]):
                continue
            ratio, tip = trap_ratio(g, s, t, fields[t])
            scored.append((ratio, s, t))
    if not scored:
        return None

    # Starts and goals must be DISJOINT sets of cells. A `maze_map` has one marker per
    # cell, so a cell serving as both would have to be written as either `r` or `g` and
    # would silently lose the other role -- which is exactly what happened once: a maze
    # emerged with four `g` markers and NO `r`, and gymnasium-robotics asserts on
    # `len(unique_reset_locations) > 0` at construction. (`c` = COMBINED exists, but it
    # makes a cell a candidate for both roles on every reset, which is a different and
    # far less controllable task distribution than these curated pairs.)
    starts, goals = [], []
    for ratio, s, t in sorted(scored, key=lambda x: -x[0]):
        if ratio < min_trap and len(starts) >= 1:
            break
        if s not in starts and s not in goals and len(starts) < n_r:
            starts.append(s)
        if t not in goals and t not in starts and len(goals) < n_g:
            goals.append(t)
        if len(starts) == n_r and len(goals) == n_g:
            break
    if not starts or not goals:
        return None

    pairs = []
    for s in starts:
        for t in goals:
            if s == t or np.hypot(s[0] - t[0], s[1] - t[1]) < min_sep:
                continue
            if not np.isfinite(fields[t][s]):
                return None          # an unreachable pair would be an unsolvable task
            ratio, tip = trap_ratio(g, s, t, fields[t])
            pairs.append({"start": s, "goal": t, "trap": ratio,
                          "geodesic": float(fields[t][s]),
                          "euclid": float(np.hypot(s[0] - t[0], s[1] - t[1]))})
    if len(pairs) < 4:
        return None
    return starts, goals, pairs


def to_maze_map(g, starts, goals):
    """Grid -> gymnasium_robotics maze_map with the r/g markers placed."""
    from gymnasium_robotics.envs.maze.maps import GOAL as G
    from gymnasium_robotics.envs.maze.maps import RESET as R

    overlap = set(map(tuple, starts)) & set(map(tuple, goals))
    if overlap:
        raise AssertionError(
            f"cells {sorted(overlap)} are marked BOTH reset and goal; one marker per cell "
            f"means one of the two roles would be silently dropped"
        )
    m = [[int(v) for v in row] for row in g]
    for r, c in starts:
        m[r][c] = R
    for r, c in goals:
        m[r][c] = G
    n_r = sum(1 for row in m for v in row if v == R)
    n_g = sum(1 for row in m for v in row if v == G)
    assert n_r and n_g, f"emitted a map with {n_r} reset and {n_g} goal cells"
    return m


# ==================================================================== env validation
def validate_in_env(maze_map, starts, goals, pairs, horizon, prefer_clearance,
                    reps=2, max_steps_frac=0.55, min_pairs=4):
    """Replay the real planner on EVERY (start, goal) pair, and drop what fails.

    The first version of this rejected a whole maze if any sampled rollout failed, and
    threw away 71% of candidates -- because a maze with eleven good pairs and one bad one
    is a good maze with a bad pair, not a bad maze. It also sampled pairs at random via
    `reset(seed=...)`, so which pairs got tested was luck.

    So: every pair is now tested explicitly through `options={"reset_cell", "goal_cell"}`,
    and failures are removed by dropping MARKERS. Pairs are the cross product of the `r`
    and `g` cells, so an individual pair cannot be deleted -- the greedy loop drops
    whichever marker accounts for the most remaining failures, which is the smallest
    change that clears them.

    Jitter is still applied on top of the forced cells (PointMaze always adds +-0.25), so
    a pair that only just works is still exercised near its limits.

    Returns (ok, reason, surviving_starts, surviving_goals, surviving_pairs, stats).
    """
    import gymnasium as gym
    import gymnasium_robotics  # noqa: F401

    from envs.adapters import adapt_observations
    from envs.planner import ControllerConfig, MazePlanner, PlannerConfig, PlannerPolicy

    gym.register_envs(gymnasium_robotics)
    env = adapt_observations(gym.make(
        "PointMaze_Large-v3", maze_map=maze_map,
        continuing_task=False, max_episode_steps=horizon))
    u = env.unwrapped
    pol = PlannerPolicy(
        MazePlanner(u.maze, boxes=None,
                    cfg=PlannerConfig(clearance_weight=4.0,
                                      prefer_clearance=prefer_clearance)),
        ControllerConfig(speed=10.0, lookahead=0.7),
    )

    bad, steps_ok = set(), []
    for k, pr in enumerate(pairs):
        sc, gc = tuple(pr["start"]), tuple(pr["goal"])
        for rep in range(reps):
            obs, _ = env.reset(seed=900000 + 97 * k + rep,
                               options={"reset_cell": np.array(sc),
                                        "goal_cell": np.array(gc)})
            pol.reset()
            contacts = t = 0
            while True:
                obs, _r, term, trunc, _ = env.step(np.asarray(pol.act(obs), np.float32))
                contacts += int(u.data.ncon > 1)
                t += 1
                if term or trunc:
                    break
            d = float(np.linalg.norm(u.data.qpos[:2] - np.asarray(u.goal, float)))
            if d > 0.45 or contacts or t > horizon * max_steps_frac:
                bad.add(k)
                break
            steps_ok.append(t)
    env.close()

    keep_s, keep_g = list(starts), list(goals)
    live = list(range(len(pairs)))
    while bad:
        # Drop the marker responsible for the most surviving failures. Ties go to the
        # side with more markers left, so a maze does not lose all its starts to keep a
        # goal that only one pair uses.
        from collections import Counter
        cs = Counter(tuple(pairs[k]["start"]) for k in bad)
        cg = Counter(tuple(pairs[k]["goal"]) for k in bad)
        bs, ns = cs.most_common(1)[0]
        bg, ng = cg.most_common(1)[0]
        drop_start = (ns, len(keep_s)) >= (ng, len(keep_g))
        if drop_start and len(keep_s) > 1:
            keep_s = [c for c in keep_s if tuple(c) != bs]
        elif len(keep_g) > 1:
            keep_g = [c for c in keep_g if tuple(c) != bg]
        else:
            break
        ks, kg = {tuple(c) for c in keep_s}, {tuple(c) for c in keep_g}
        live = [k for k in range(len(pairs))
                if tuple(pairs[k]["start"]) in ks and tuple(pairs[k]["goal"]) in kg]
        bad = {k for k in bad if k in live}

    kept = [pairs[k] for k in live]
    if len(kept) < min_pairs:
        return False, f"only {len(kept)} pairs survived", None, None, None, None
    if not steps_ok:
        return False, "no pair completed", None, None, None, None
    return (True, "", keep_s, keep_g, kept,
            (float(np.mean(steps_ok)), int(max(steps_ok))))


# =========================================================================== driver
def tier_of(median_trap):
    if median_trap < 1.15:
        return "easy"
    return "medium" if median_trap < 2.5 else "hard"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=300)
    ap.add_argument("--reps", type=int, default=2,
                    help="planner rollouts per (start, goal) pair during validation")
    ap.add_argument("--prefer-clearance", type=float, default=0.45)
    ap.add_argument("--max-attempts", type=int, default=600)
    ap.add_argument("--out", default="ppo_sr/test_mazes.py")
    ap.add_argument("--report", default="docs/diversity/maze_bank.json")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    fams = list(FAMILIES)
    accepted, seen_hash, rejects = [], set(), {}
    t0 = time.time()
    attempts = 0
    per_fam_target = max(1, a.target // len(fams))

    while len(accepted) < a.target and attempts < a.max_attempts:
        attempts += 1
        # Round-robin over families, biased toward whichever is behind, so the bank is
        # not dominated by whichever family happens to validate most easily.
        counts = {f: sum(m["family"] == f for m in accepted) for f in fams}
        fam = min(fams, key=lambda f: (counts[f], rng.random()))
        h = int(rng.choice([5, 7, 7, 9, 9, 11]))
        w = int(rng.choice([8, 8, 10, 10, 12]))
        g = FAMILIES[fam](rng, h, w)

        if not connected(g):
            rejects["disconnected"] = rejects.get("disconnected", 0) + 1
            continue
        key = hash(g.tobytes())
        if key in seen_hash:
            rejects["duplicate"] = rejects.get("duplicate", 0) + 1
            continue
        picked = pick_pairs(g, rng)
        if picked is None:
            rejects["no_valid_pairs"] = rejects.get("no_valid_pairs", 0) + 1
            continue
        starts, goals, pairs = picked
        mm0 = to_maze_map(g, starts, goals)

        ok, reason, starts, goals, pairs, st = validate_in_env(
            mm0, starts, goals, pairs, a.horizon, a.prefer_clearance, reps=a.reps)
        if ok:
            mean_steps, max_steps = st
            mm = to_maze_map(g, starts, goals)
        if not ok:
            # Normalise to a BUCKET, not the literal message: "planner needs 245 of 300
            # steps" and "...300 of 300..." are the same rejection reason and must not
            # become two rows in the report.
            key = ("pairs did not survive" if reason.startswith("only")
                   else reason.split("(")[0].strip())
            rejects[key] = rejects.get(key, 0) + 1
            continue

        seen_hash.add(key)
        traps = [p["trap"] for p in pairs]
        accepted.append({
            "name": f"{fam}_{len(accepted):02d}",
            "family": fam, "rows": h, "cols": w,
            "maze_map": mm,
            "n_starts": len(starts), "n_goals": len(goals), "n_pairs": len(pairs),
            "trap_median": float(np.median(traps)),
            "trap_max": float(np.max(traps)),
            "trap_frac_above_1_3": float(np.mean(np.array(traps) >= 1.3)),
            "tier": tier_of(float(np.median(traps))),
            "planner_mean_steps": mean_steps, "planner_max_steps": max_steps,
            "pairs": [{k: (list(v) if isinstance(v, tuple) else v)
                       for k, v in p.items()} for p in pairs],
        })
        m = accepted[-1]
        print(f"  [{len(accepted):2d}/{a.target}] {m['name']:<16} {h}x{w} "
              f"tier={m['tier']:<6} pairs={m['n_pairs']:<3} "
              f"trap med={m['trap_median']:.2f} max={m['trap_max']:.2f} "
              f"planner={mean_steps:.0f} steps", flush=True)

    print(f"\nattempted {attempts}, accepted {len(accepted)}, "
          f"rejected {attempts - len(accepted)} in {time.time() - t0:.0f}s")
    for k, v in sorted(rejects.items(), key=lambda x: -x[1]):
        print(f"  rejected: {k:<28} {v}")

    if not accepted:
        raise SystemExit("no mazes accepted")

    # ---- split BY MAP, 60/20/20, stratified by tier so each split spans the difficulty
    by_tier: dict[str, list] = {}
    for m in accepted:
        by_tier.setdefault(m["tier"], []).append(m)
    train, val, test = [], [], []
    for tier, ms in by_tier.items():
        rng.shuffle(ms)
        n = len(ms)
        n_te = max(1, round(n * 0.2))
        n_va = max(1, round(n * 0.2)) if n - n_te >= 2 else 0
        test += ms[:n_te]
        val += ms[n_te:n_te + n_va]
        train += ms[n_te + n_va:]
    for m in train:
        m["split"] = "train"
    for m in val:
        m["split"] = "val"
    for m in test:
        m["split"] = "test"

    tiers = {t: len(v) for t, v in sorted(by_tier.items())}
    fam_counts = {f: sum(m["family"] == f for m in accepted) for f in fams}
    print(f"\nsplit by MAP: {len(train)} train / {len(val)} val / {len(test)} test")
    print(f"tiers: {tiers}")
    print(f"families: {fam_counts}")
    print(f"total (start, goal) pairs: {sum(m['n_pairs'] for m in accepted)}")

    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(
        {"seed": a.seed, "horizon": a.horizon, "attempts": attempts,
         "rejects": rejects, "tiers": tiers, "families": fam_counts,
         "mazes": accepted}, indent=1))
    print(f"wrote {a.report}")

    _emit_module(Path(a.out), accepted, a)
    print(f"wrote {a.out}")


def _emit_module(path: Path, mazes: list, a) -> None:
    L = ['"""The Track B maze bank -- GENERATED by scripts/make_test_mazes.py. Do not edit.',
         "",
         "Every maze here was validated in the real MuJoCo environment: the geometric",
         "planner reaches the goal from every (start, goal) pair with ZERO wall contacts,",
         f"in at most {int(a.horizon * 0.55)} of the {a.horizon}-step horizon.",
         "",
         "`SPLIT` is by MAP, never by transition or by episode. Test maps are unseen during",
         "demonstration generation, BC and RL training alike.",
         "",
         "`TRAP` records the median greedy-descent trap ratio per maze -- the quantity that",
         "decides whether an arm optimising -d(s_T, g) can be caught in a dead end, and",
         "therefore whether this maze discriminates PPO from PPO-SR at all. Stratify by it",
         "before concluding anything about Sibling Rivalry.",
         '"""',
         "", "from __future__ import annotations", "",
         "from gymnasium_robotics.envs.maze.maps import GOAL as G",
         "from gymnasium_robotics.envs.maze.maps import RESET as R", "",
         f"HORIZON = {a.horizon}", "", "MAZES = {"]
    for m in mazes:
        L.append(f'    # {m["name"]}: family {m["family"]}, {m["rows"]}x{m["cols"]}, '
                 f'tier {m["tier"]}, {m["n_pairs"]} pairs, '
                 f'trap median {m["trap_median"]:.2f} max {m["trap_max"]:.2f}, '
                 f'planner {m["planner_mean_steps"]:.0f} steps')
        L.append(f'    "{m["name"]}": [')
        for row in m["maze_map"]:
            cells = ", ".join("R" if v == "r" else "G" if v == "g" else str(v) for v in row)
            L.append(f"        [{cells}],")
        L.append("    ],")
    L.append("}")
    L.append("")
    L.append("SPLIT = {")
    for s in ("train", "val", "test"):
        names = [m["name"] for m in mazes if m["split"] == s]
        L.append(f'    "{s}": {names!r},')
    L.append("}")
    L.append("")
    L.append("TIER = {")
    for m in mazes:
        L.append(f'    "{m["name"]}": "{m["tier"]}",')
    L.append("}")
    L.append("")
    L.append("TRAP = {")
    for m in mazes:
        L.append(f'    "{m["name"]}": {m["trap_median"]:.3f},')
    L.append("}")
    L.append("")
    L.append("FAMILY = {")
    for m in mazes:
        L.append(f'    "{m["name"]}": "{m["family"]}",')
    L.append("}")
    L.append("")
    L.append("""

def maze_map(name: str) -> list[list]:
    \"\"\"A COPY: `gym.make` stores the kwarg on the env spec and PointMaze reads it on
    every construction, so handing out the module-level list would let one caller mutate
    the definition for every later env in the process.\"\"\"
    if name not in MAZES:
        raise ValueError(f"unknown maze {name!r}; expected one of {sorted(MAZES)}")
    return [list(row) for row in MAZES[name]]


def split(which: str) -> list[str]:
    if which not in SPLIT:
        raise ValueError(f"split must be one of {sorted(SPLIT)}, got {which!r}")
    return list(SPLIT[which])
""")
    path.write_text("\n".join(L))


if __name__ == "__main__":
    main()
