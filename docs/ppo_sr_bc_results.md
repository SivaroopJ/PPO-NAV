# Section A — same observation: does BC cut PPO-SR's wall contact?

Branch `PPO_SR_BC`. Implementation notes, the demonstrator recalibration and the epoch
selection are in `docs/ppo_sr_bc.md`; the frozen baseline snapshot is
`docs/ppo_sr_bc_baseline.md`. Interactive replays:
<https://claude.ai/code/artifact/a178332f-f3dd-4a6c-9eea-e335f00914d8>

**Every row below uses the same 8-dimensional observation** — `[pos, goal, pos, velocity]`,
no obstacle information of any kind — the same two mazes, the same horizon (250), the same
PPO hyperparameters and the same 1.5M-step budget. `bcsr_*` differs from `sr_*` in
`init_from` and nothing else. PPO and PPO-SR are the **existing** Sibling-Rivalry runs,
re-evaluated for the clearance column but never retrained.

Success and collision are measured over **500 greedy episodes at evaluation seed 0**;
RL arms are 5 training seeds, BC is 3. Collision is exact MuJoCo contact (`data.ncon > 1`).
Demonstration seeds start at 100000 and BC model selection used seed 7, so nothing reported
here was tuned on.

---

### Section A -- medium maze (8-d observation)

| Method | n | Success | Collision (step) | Collision (ep) | Min clearance | Return | Length | Final dist | Path len | Steps to 50% | Steps to 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PPO | 5 | 0.955 ± 0.042 | 0.320 ± 0.067 | 1.000 ± 0.000 | 0.067 ± 0.002 | 0.955 ± 0.042 | 141.8 ± 4.3 | 0.446 ± 0.010 | 6.84 ± 0.17 | 204k | 291k |
| PPO-SR | 5 | 0.968 ± 0.064 | 0.412 ± 0.175 | 1.000 ± 0.000 | 0.075 ± 0.003 | 0.968 ± 0.064 | 148.6 ± 9.9 | 0.432 ± 0.013 | 6.80 ± 0.41 | 132k | 172k |
| BC only (0 env steps) | 3 | 0.935 ± 0.023 | 0.010 ± 0.004 | 0.083 ± 0.035 | 0.162 ± 0.005 | 0.935 ± 0.023 | 125.2 ± 2.6 | 0.530 ± 0.060 | 5.82 ± 0.10 | never | never |
| BC -> PPO | 5 | 0.921 ± 0.091 | 0.056 ± 0.048 | 0.515 ± 0.313 | 0.119 ± 0.029 | 0.921 ± 0.091 | 136.8 ± 20.6 | 0.557 ± 0.135 | 6.18 ± 0.49 | 4k | 28k |
| **BC -> PPO-SR** | 5 | 0.986 ± 0.020 | 0.047 ± 0.028 | 0.746 ± 0.252 | 0.102 ± 0.022 | 0.986 ± 0.020 | 143.0 ± 15.1 | 0.488 ± 0.093 | 6.05 ± 0.19 | 4k | 150k |

### Section A -- hard maze (8-d observation)

| Method | n | Success | Collision (step) | Collision (ep) | Min clearance | Return | Length | Final dist | Path len | Steps to 50% | Steps to 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PPO | 5 | 0.050 ± 0.076 | 0.743 ± 0.083 | 1.000 ± 0.000 | 0.077 ± 0.006 | 0.050 ± 0.076 | 244.4 ± 8.6 | 1.628 ± 0.244 | 5.98 ± 0.47 | 112k (1/5) | 360k (1/5) |
| PPO-SR | 5 | 0.792 ± 0.396 | 0.293 ± 0.173 | 0.813 ± 0.345 | 0.099 ± 0.045 | 0.792 ± 0.396 | 170.9 ± 42.4 | 1.119 ± 1.377 | 7.40 ± 1.30 | 522k (4/5) | 571k (4/5) |
| BC only (0 env steps) | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.241 ± 0.006 | 1.000 ± 0.000 | 127.1 ± 0.3 | 0.436 ± 0.000 | 6.17 ± 0.01 | never | never |
| BC -> PPO | 5 | 0.447 ± 0.052 | 0.581 ± 0.114 | 1.000 ± 0.000 | 0.077 ± 0.002 | 0.447 ± 0.052 | 203.1 ± 6.5 | 2.757 ± 0.377 | 8.52 ± 0.19 | 2k | 2k |
| **BC -> PPO-SR** | 5 | 0.804 ± 0.242 | 0.259 ± 0.280 | 0.780 ± 0.390 | 0.114 ± 0.064 | 0.804 ± 0.242 | 164.2 ± 26.8 | 1.119 ± 0.848 | 7.38 ± 1.00 | 2k | 2k |


---

## 1. The headline

**On medium, BC → PPO-SR does exactly what the hypothesis predicted.** Against PPO-SR:

| | PPO-SR | BC → PPO-SR | change |
|---|---:|---:|---|
| Success | 0.968 ± 0.064 | **0.986 ± 0.020** | +0.018, and the seed spread falls 3× |
| Collision (step) | 0.412 ± 0.175 | **0.047 ± 0.028** | **8.8× fewer** |
| Collision (episode) | 1.000 ± 0.000 | 0.746 ± 0.252 | 1.000 was every episode |
| Min clearance | 0.075 ± 0.003 | 0.102 ± 0.022 | +36% |
| Path length | 6.80 | 6.05 | shorter |
| Steps to 50% success | 132k | **4k** | 33× |

Success went **up**, not down. That is the result the experiment was built to test.

**On hard it does not.** BC → PPO-SR scores 0.804 ± 0.242 against PPO-SR's 0.792 ± 0.396,
with collision 0.259 vs 0.293 — inside the noise on both. The reason is not that BC failed;
it is that **BC alone is already the best policy on hard by every metric, and RL fine-tuning
destroys it**:

| hard | Success | Collision (step) | Collision (ep) | Min clearance | Env steps |
|---|---:|---:|---:|---:|---:|
| **BC only** | **1.000 ± 0.000** | **0.000 ± 0.000** | **0.000 ± 0.000** | **0.241** | **0** |
| BC → PPO-SR | 0.804 ± 0.242 | 0.259 ± 0.280 | 0.780 ± 0.390 | 0.114 | 1.5M |
| BC → PPO | 0.447 ± 0.052 | 0.581 ± 0.114 | 1.000 ± 0.000 | 0.077 | 1.5M |
| PPO-SR | 0.792 ± 0.396 | 0.293 ± 0.173 | 0.813 ± 0.345 | 0.099 | 1.5M |
| PPO | 0.050 ± 0.076 | 0.743 ± 0.083 | 1.000 ± 0.000 | 0.077 | 1.5M |

A policy trained on 100 planner demonstrations and **zero environment interactions** beats
1.5M steps of every RL arm on the maze those arms find hardest. This reproduces week 3's
offline→online collapse finding on a new task rather than contradicting it.

## 2. Does Sibling Rivalry still contribute after BC initialisation? Yes, decisively.

This is the ablation that separates "BC did it" from "SR did it", and it is the clearest
signal in the table:

| | BC → PPO | BC → PPO-SR |
|---|---:|---:|
| medium, success | 0.921 ± 0.091 | **0.986 ± 0.020** |
| medium, collision (step) | 0.056 | **0.047** |
| **hard, success** | **0.447 ± 0.052** | **0.804 ± 0.242** |
| hard, collision (step) | 0.581 | **0.259** |

On hard, SR retains **1.8× the success** and less than half the collision rate of plain PPO
from the identical initialisation. Sibling Rivalry is not made redundant by an expert prior —
it is what stops ordinary PPO from demolishing one.

That is worth stating against the prior expectation. The smoke run showed sibling separation
ρ collapsing to **0.016** at BC init against ε = 2.25, which pins `accept_rate_c` at 1.0 and
should make Algorithm 1's filtering inert — the SR reward `min(0, −d(s_T,g) + d(s_T,ḡ))` goes
to ≈ 0 when siblings coincide. The prediction was that BC → PPO-SR would degenerate toward
BC → PPO. **It does not.** Whatever SR is contributing here, it is not the ε filter; the
likely candidate is the anti-goal-conditioned critic, and `abl_noag` under BC init would
test it.

## 3. Episode-matched diagnosis (Cases A–D)

Both policies run on **identical evaluation seeds**, so start, goal and maze are the same and
only the policy differs. 200 episodes, `scripts/sr_bc_cases.py`.

| | medium, seed 1 | hard, seed 4 | hard, seed 1 |
|---|---:|---:|---:|
| A — both safe | 0 | 11 | 0 |
| B — PPO-SR reaches goal but collides | 81 | 1 | 106 |
| **C — BC → PPO-SR safe where PPO-SR collided** | **119** | **188** | 0 |
| D — PPO-SR succeeds, BC → PPO-SR fails | **0** | **0** | 94 |
| contacts/episode, PPO-SR → BC → PPO-SR | 60.4 → **1.5** | 28.0 → **0.02** | 51.3 → 137.1 |
| min clearance, PPO-SR → BC → PPO-SR | 0.079 → 0.131 | 0.094 → **0.242** | 0.071 → 0.078 |
| path length | 6.86 → 5.79 | 6.24 → 6.66 | 6.58 → 8.03 |

On medium seed 1 the improvement is **not a route change** — path length *falls* from 6.86 to
5.79 while contacts fall 40×, i.e. the policy takes a shorter path and stops scraping. That
is local obstacle handling, not different exploration, which is the distinction §21 of the
brief asked to establish.

On hard seed 4 the effect is larger still: contacts 28.0 → **0.02 per episode**, clearance
0.094 → 0.242 (the expert's own margin), 188 of 200 episodes strictly improved, **zero
regressions**.

Hard seed 1 is the opposite case and is reported as measured: BC → PPO-SR collapsed there
and is worse than PPO-SR on every axis. Which brings us to the real story on hard.

## 4. Hard is bimodal, and that is the finding

Per-seed BC → PPO-SR on hard:

| seed | success | collision (step) | collision (ep) | min clearance |
|---|---:|---:|---:|---:|
| 1 | 0.562 | 0.699 | 1.000 | 0.079 |
| 2 | 0.458 | 0.481 | 1.000 | 0.073 |
| 3 | 1.000 | 0.059 | 0.894 | 0.094 |
| **4** | **1.000** | **0.000** | **0.004** | **0.240** |
| 5 | 1.000 | 0.054 | 1.000 | 0.083 |

Three of five seeds keep the BC success rate; **one (seed 4) keeps the BC policy essentially
intact**, clearance 0.240 against BC's 0.241. Two collapse to ~0.5 and start scraping.

PPO-SR from scratch is bimodal on hard in the same way (4/5 seeds escape the decoy corridor,
`docs/ppo_sr_bc_baseline.md`). BC initialisation **narrows** the spread — 0.242 vs 0.396 —
without eliminating it. The mean hides both facts, which is why the per-seed table is here.

## 5. Sample efficiency

`Steps to 50% training success`, from `sr.csv`:

| | PPO-SR | BC → PPO-SR |
|---|---:|---:|
| medium | 132k | **4k** |
| hard | 522k (4/5 seeds ever reach it) | **2k** (5/5) |

BC reaches the threshold in the first or second iteration because it starts above it. The
honest framing: this is not faster *learning*, it is a better *starting point* — and on hard
the subsequent 1.5M steps make it worse, not better.

**BC's own cost, reported separately as required:** 100 planner episodes per maze
(~12k transitions, ~40 s of planning) and ~2 min of cloning at 1500 epochs, using **zero**
environment interactions. Each RL arm used 1.5M environment steps at ~20 min per run.

## 6. Answers to the questions in §30 of the brief

1. **Does BC reduce collisions?** On medium, decisively: 8.8× fewer collision-steps, 40×
   fewer contacts per episode on matched seeds, +36% clearance, and success *up*. On hard,
   BC alone reduces them to zero; BC followed by RL does not hold that.
2. **Does BC generalise to unseen maps?** **Not tested here, and not testable under this
   observation.** The policy sees position, goal and velocity — no obstacle information — and
   week 3 measured cross-maze transfer at 0.095, below the 0.106 random baseline. This is
   Track A's stated boundary and the entire reason Track B exists. No generalisation claim is
   made from these numbers.
3. **Does PPO fine-tuning improve BC?** On medium, yes: 0.935 → 0.986 success. On hard, no —
   it destroys it (1.000 → 0.804 with plain PPO at 0.447).
4. **Does Sibling Rivalry remain useful after BC init?** Yes — §2. It is the difference
   between 0.447 and 0.804 on hard.
5. **Does BC improve sample efficiency?** It replaces the early phase entirely (132k → 4k,
   522k → 2k), at the cost of 100 demonstrations and no environment steps.
6. **Does BC reduce exploration?** Measurably: at BC init sibling separation ρ = 0.016 against
   a fresh policy's ε = 2.25, and learned σ is 0.08–0.16 against a fresh 1.0. On hard this is
   plausibly why two seeds still collapse — the policy cannot explore its way out of a decoy
   it has been placed near.
7. **Does BC change path efficiency?** It improves it. Medium 6.80 → 6.05 aggregate, 6.86 →
   5.79 on matched episodes, and episode length 148.6 → 143.0.
8. **Does the collision reduction persist across seeds?** On medium yes — all 5 seeds are
   between 0.012 and 0.092 collision-step against PPO-SR's 0.412. On hard it is bimodal (§4).
9. **CPU time per stage?** Demonstrations ~40 s/maze; diversity audit ~2 min/maze; BC ~2
   min/checkpoint; each RL run ~20 min; the 20-run sweep 86 min at 5-wide; evaluation ~2 min
   per checkpoint at 500 episodes. All CPU, 2 threads per process.
10. **Is the BC complexity justified?** On medium, yes without qualification. On hard the
    honest answer is that **the planner-plus-BC pipeline is justified and the RL stage is
    not** — BC alone is 1.000/0.000 there and every RL arm is worse.

## 7. What this does not show

* **Nothing here is a generalisation result.** One fixed start and one fixed goal per maze,
  ±0.25 jitter, two hand-built layouts. §2 of `docs/ppo_sr_bc.md` measures the demonstration
  set as effectively 3 distinct routes on medium and **1** on hard.
* **The collision reduction is not attributable to obstacle perception**, because the policy
  has none. It is attributable to imitating a demonstrator whose minimum clearance is 0.156
  (medium) / 0.228 (hard) — a wide-berth route memorised for a fixed map.
* **BC cannot teach recovery.** The demonstration set contains no state closer than 0.156 to a
  wall, so once a policy drifts into contact it is outside the data. This is the most likely
  reason medium's collision-*episode* rate is 0.746 while its collision-*step* rate is 0.047:
  brief scrapes it was never shown how to avoid. `gen_demos --mode noisy` is the designed
  remedy and has not been run.
* **`BC → PPO` and `BC → PPO-SR` both use actor-only initialisation.** `--fit-value` could
  pretrain a critic for the PPO arm but not for the SR arm, whose critic takes the anti-goal.
  Holding both to actor-only makes them comparable; it may understate BC → PPO.
* **Hard's two collapsed seeds are not explained**, only measured.

## 8. Reproduction

```bash
make track-a        # demos -> diversity audit -> BC -> sweep -> eval -> table
make cases-sr-bc    # the episode-matched Case A-D analysis
make viewer-sr      # the interactive artifact
make test           # 532 pass
```

Figures: `figures/sr_bc_cases_medium.png`, `figures/sr_bc_cases_hard.png`,
`figures/sr_bc_cases_hard_s4.png`. Per-run JSON in `docs/diversity/`.

## 9. Track B has not been started

Everything above is Track A: the 8-d observation, unchanged. Track B — an obstacle-aware
observation (wall lidar), a wider actor, a validated maze bank and unseen-map evaluation —
is designed in the approved plan and **not implemented**. Its results must never be merged
into the tables above without labelling the observation space, because it answers a
different question.
