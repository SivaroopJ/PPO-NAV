# RESULTS — dynamic goals on GridNav

Week 2, task 3 (`PLAN_Week2.md` §6). Branch `feat/gridnav-dynamic-goal`.

Task 3(b) — goal motion **without** constraints — is 5×5, `max_steps: 40`. Task
3(a) — the same motions **with** a constraint — is 8×8, `max_steps: 48`, using
the constraint blocks from `RESULTS_CONSTRAINTS.md` verbatim so only the goal
motion varies. 1M steps, 3 seeds, evaluated over 500 episodes at seed 0.

Goal speed is `goal_move_steps / goal_move_every`. The second knob exists because
`RESULTS.md` §3 found the performance cliff sits at k=1, which is the saturation
point of `goal_move_every` alone.

---

## 0. Summary

* **PPO solves every goal motion except one.** Static, random walk at every rate,
  double speed, and a deterministic patrol all reach **100% success at 0.98–1.00
  optimality**. Only `flee` at full speed resists, at 5–8%.
* **Speed is not difficulty.** A faster random-walk goal is *easier* to catch, at
  every grid size. Motion without drift is diffusion, and diffusion does not
  evade. Only `flee` has drift, and only `flee` is hard.
* **PPO beats a hand-written pursuit heuristic on the patrol, and loses to it on
  the flee.** On a deterministic patrol a greedy chaser scores 31.8% and PPO
  scores 100%; on a fleeing goal the chaser scores 12.4% and PPO 8%.
* **With a constraint present, goal motion stops mattering.** Success is
  0.33 / 0.33 / 0.24 at k = 3 / 2 / 1 — the constraint sets the difficulty, and
  the moving goal barely adds to it.

---

## 1. Task 3(b) — dynamic goal, no constraints

Greedy policy; sampling agrees to within 0.01 on every row.

| config | motion | success | optimality | ev_peak |
|---|---|---|---|---|
| `ppo_dg_static` | static (control) | 1.000 | **1.000** | 0.988 |
| `ppo_dg_rw_k3` | random walk, every 3 | 1.000 | 0.998 | 0.874 |
| `ppo_dg_rw_k2` | random walk, every 2 | 1.000 | 0.998 | 0.822 |
| `ppo_dg_rw_k1` | random walk, every step | 1.000 | 0.980 | 0.730 |
| `ppo_dg_rw_k1s2` | random walk, **2 cells/step** | 1.000 | 0.983 | 0.482 |
| `ppo_dg_patrol_k1` | deterministic patrol | 1.000 | 0.997 | 0.957 |
| `ppo_dg_flee_k2` | flees, every 2 | 1.000 | 0.989 | 0.950 |
| `ppo_dg_flee_k1` | **flees, every step** | **0.079** | **−0.301** | 0.101 |

`RESULTS.md` §3 measured a policy trained at k=1 (with `max_steps: 20`) at 0.976
optimality. This branch gets 0.980 at `max_steps: 40`. **Gate 3 passes** — the
refactor into `goal_move_mode` / `goal_move_steps` did not change the default
path, which is separately verified RNG-draw-for-RNG-draw against commit
`3d65930`.

### 1.1 Speed is a diffusion knob, not a difficulty knob

This was the question the plan set out to answer, and the answer is the opposite
of the assumption. Measured with a greedy-chase heuristic over 400 episodes,
before any training:

| grid | speed 1 | speed 2 | speed 3 |
|---|---|---|---|
| 5×5 | 51.0% | **99.8%** | 96.8% |
| 8×8 | 50.0% | **100.0%** | 99.8% |
| 12×12 | 49.8% | **100.0%** | 100.0% |

Faster is easier, at every grid size. The mechanism: **a random walk has no
drift**, so raising its speed does not make it flee — the pursuer still closes at
one cell per step either way. What speed changes is *blocking*. At speed 1 the
goal achieves its full displacement every time (1.00 of 1); at speed 2 it manages
only 1.89 of 2, because the extra cell is often into a wall or the agent. Being
blocked is being cornered. Mean distance change per step goes from −0.11 to
−0.47.

PPO agrees: `rw_k1` and `rw_k1s2` both reach 1.000 success, and the doubled speed
is marginally *better* on optimality (0.983 against 0.980).

Speed only means difficulty where the motion has drift — which is `flee` alone.
`flee_k2` (drift, half rate) is solved at 0.989; `flee_k1` (drift, full rate)
collapses to 0.079.

`RESULTS_CONSTRAINTS.md` §2.2 found the same mechanism independently for a moving
*constraint*: `move_every` 1 / 2 / 4 gives success 1.000 / 0.720 / 0.583, with the
fastest again the easiest. Two different moving objects, same conclusion.

### 1.2 The patrol inverts the naive baseline

Before training, on `patrol_k1`:

| policy | success |
|---|---|
| random | 61.8% |
| hand-written greedy chase | **31.8%** |
| PPO (trained) | **100.0%** |

Pursuing a deterministic mover is *worse than random*: the chaser locks into a
trailing orbit it never closes, while random motion stumbles into the goal's
path. PPO learns interception rather than pursuit, and solves it outright at
0.997 optimality. This is the clearest case in the week of a learned policy
beating an obvious hand-written one.

### 1.3 The one failure, and what it actually is

`flee_k1` is the only unsolved config in task 3(b). Measured on the same env, 500
episodes:

| policy | success | mean final distance to goal |
|---|---|---|
| random | 3.2% | 5.56 |
| PPO, greedy | **7.9%** | **2.88** |
| PPO, sampling | 5.1% | 3.51 |
| hand-written greedy chase | **12.4%** | 2.85 |

PPO learns *pursuit* — it halves the final distance relative to random, matching
the hand-written chaser — and fails at *capture*. So does the chaser. This is a
property of the task, not of the optimiser: a single pursuer of equal speed
cannot in general catch an evader on an open grid, because the evader has an
escape direction at every step. Winning requires cornering, which needs several
moves of lookahead against an evader that is itself avoiding corners.

Note the training-curve summary reports success 0.000 for this config while
evaluation reports 5–8%. The training figure is a tail-mean over the last 10% of
a run whose episodes almost never terminate early, with the learning rate
annealed to near zero; the evaluation protocol (500 fresh episodes, seed 0) is
the number to quote.

---

## 2. Task 3(a) — dynamic goal WITH constraints

8×8, `max_steps: 48`, the `static` constraint from `configs/gridnav_c_static.yaml`
unchanged. **Sampling policy**, because a blocking constraint livelocks the
greedy one (`RESULTS_CONSTRAINTS.md` §3).

| config | constraint | goal | success | violations/ep | ev_peak |
|---|---|---|---|---|---|
| `ppo_dgc_static_k3` | static | rw, every 3 | 0.331 | 0.78 | 0.523 |
| `ppo_dgc_static_k2` | static | rw, every 2 | 0.328 | 0.72 | 0.565 |
| `ppo_dgc_static_k1` | static | rw, every step | 0.237 | 0.63 | 0.689 |
| `ppo_dgc_moving_k2` | **moving** | rw, every 2 | **0.745** | 0.98 | 0.198 |
| `ppo_dgc_periodic_k2` | periodic 3-in-6 | rw, every 2 | 0.232 | 0.40 | 0.873 |

For reference, the same constraints with a **static** goal
(`RESULTS_CONSTRAINTS.md` §2): `static` 0.340, `moving_k2` 0.720,
`periodic_6_3` 0.224.

**On success alone, `dgc_static_k2` does not beat random.** Measured on that
exact config over 2000 episodes, a random policy scores 0.328 success — the same
0.328 the trained policy reaches. The policy is not useless there: it halves the
violations (0.716 against 1.653) and improves optimality (−0.818 against −1.818),
so it is reaching the goal as often while breaking the constraint half as much.
But the honest statement is that under this observation encoding, a constrained
moving-goal task at 1M steps yields a policy whose *goal-reaching* is
indistinguishable from chance. §2.05 of `RESULTS_CONSTRAINTS.md` gives the
reason — the full-grid absolute-coordinate encoding — and the fix.

**The constraint sets the difficulty; the goal motion barely adds to it.**
Compare like for like:

| constraint | static goal | goal rw k=2 | change |
|---|---|---|---|
| `static` | 0.340 | 0.328 | −0.012 |
| `moving` | 0.720 | 0.745 | +0.025 |
| `periodic` | 0.224 | 0.232 | +0.008 |

Every difference is within seed noise. Yet with **no** constraint, the identical
goal motions are all solved at 1.000. So the two difficulties do not compose:
adding a constraint takes success from 1.00 to ~0.33, and adding goal motion on
top of that changes nothing measurable. Only at k=1 — the fastest goal — does a
further drop appear (0.237), and even that is modest.

The plain reading is that the constraint already prevents the agent from
executing a direct path, and once it cannot go straight to the goal, whether the
goal is also drifting is second-order.

---

## 3. The transfer matrix

`scripts/transfer_matrix.py` evaluates every checkpoint at every goal speed —
`RESULTS.md` §3's zero-shot question, run systematically rather than as three
hand-run evaluations. Legal because observation dimension is fixed within a grid
size; the script refuses `--axis env.size` outright, because a checkpoint cannot
load across sizes at all (`RESULTS.md` §6).

300 episodes, greedy, seed 0. Rows are the speed a policy was **trained** at,
columns the speed it is **evaluated** at. Cells are `optimality_ratio`.

| trained at ↓ / evaluated at → | k=0 (static) | k=3 | k=2 | k=1 |
|---|---|---|---|---|
| `ppo_dg_static` | **+1.000** | +0.998 | +0.998 | +0.311 |
| `ppo_dg_rw_k3` | +1.000 | +0.998 | +0.998 | +0.311 |
| `ppo_dg_rw_k2` | +1.000 | +0.998 | +0.998 | +0.311 |
| `ppo_dg_rw_k1` | +0.494 | +0.981 | +0.980 | **+0.979** |

This reproduces `RESULTS.md` §3 — flat down to k=2, a cliff at k=1 — and answers
the direction it did not test. **The k=1-trained policy transfers *up* to every
slower speed at ≥0.98, but scores only 0.494 on a static goal**, against a random
baseline of 0.261 there. Training on the hardest setting does not dominate: it
buys robustness to motion and gives up optimality when there is none. Neither
policy generalises to the other's regime, so "train on the hardest variant" is
not the free lunch it is often assumed to be.

> **On the three identical rows.** `static`, `rw_k3` and `rw_k2` agree to four
> decimal places in every column, which is also exactly what a broken evaluation
> harness looks like, so it was checked rather than assumed. They are genuinely
> different networks: the weights differ by up to 0.41, their greedy actions
> disagree on 15% of visited states, and on **147 of 300 episodes they take
> completely different action sequences**. They score identically because the
> *outcome* is set by the initial geometry and the seeded goal walk rather than
> by the policy — every failed episode returns exactly −0.40 (40 steps × −0.01),
> and the successful ones are caught at the same step counts. The metric is
> saturated at k≥2 and degenerate at k=1; it is the trajectories, not the scores,
> that show the policies differ.

---

## 4. Reproducing

```bash
make test                      # 219 tests, 25 of them for this branch
make sweep-dynamic-goal        # 13 configs x 3 seeds, 7-wide
make transfer-dynamic-goal     # train-speed x eval-speed matrix (eval only)
make summarize-dynamic-goal
```

`goal_move_mode: random_walk` with `goal_move_steps: 1` is the original
`_random_walk_goal`, RNG draw for RNG draw — verified against a clean worktree at
`3d65930`, so `RESULTS.md` §3 remains reproducible.

## 5. Open

* `flee_k1` is unsolved and, on the evidence of §1.3, may be close to unsolvable
  for a single equal-speed pursuer. The honest follow-up is not more training but
  a slower evader (`goal_move_every: 2` is already solved at 0.989) or a larger
  `max_steps`, to establish where the boundary actually is.
* Task 3(a)'s numbers inherit the constraint branch's 1M-step / 48-step budget,
  and nothing here separates "budget-limited" from "difficulty-limited". A single
  longer run of `gridnav_dgc_static_k2` would settle it and has not been done.
* The transfer matrix covers only the random-walk family. The more interesting
  question — does a policy trained against a *deterministic patrol* handle a
  random walk, or has it learned to exploit the pattern? — is a few minutes of
  evaluation away and is not answered here.
* On `dgc_static_k2` PPO reaches exactly the random policy's success rate (0.328)
  while more than halving its violations (0.72 against 1.65). It has learned
  where not to go and not how to get where it is going. That decomposition is
  only visible because cost is logged separately from reward, and it is precisely
  the regime PPO-Lagrangian exists for.
