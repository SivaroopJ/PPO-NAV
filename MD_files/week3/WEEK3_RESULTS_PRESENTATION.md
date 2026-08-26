# Week 3 — Continuous 2D Navigation with PPO

### From standard PPO + LiDAR to reward geometry, Sibling Rivalry and Behavioural Cloning

---

## 1. The problem

An agent must reach a goal in a **continuous 2D world** while avoiding obstacles.

```text
  Start ●────────┐
                 │
      ███████████│
      █          │
      █          └────────► ◎ Goal
      █
      █████
```

* The agent is a **holonomic point / ball** — it moves directly in x and y, no heading, no turning radius.
* Action is a 2-D continuous vector `[vx, vy] ∈ [-1, 1]²`.
* Obstacles are walls, boxes, or moving circles depending on the environment.
* Success = reaching the goal region. Failure = collision or running out of time.

> **The whole week is about one question:** what does the agent need to be *told*
> (observation and reward) before PPO can solve this reliably?

---

## 2. What does the agent see?

```text
   LiDAR rays          relative goal          own velocity
  (local geometry)     (where to go)          (own state)
        │                    │                    │
        └────────────────────┼────────────────────┘
                             ▼
                            PPO
                             ▼
                         [vx, vy]
```

Each LiDAR ray answers one question: *"how far is the nearest obstacle in this
direction?"* — clipped and normalised, so the number means the same thing on any map.

That is **local** information only. Nothing in the observation says where the goal
is *around* a wall, or where the corridor leads. Remember this — it is the hinge of
the whole week.

---

## 3. Baseline: PPO + LiDAR + dense reward

The standard recipe, and the one we ran first:

```text
   24 LiDAR rays + relative goal + velocity
                     ↓
              PPO (MLP 256×256)
                     ↓
                  [vx, vy]
```

| Ingredient | Choice |
|---|---|
| Observation | 24 rays (15° apart) + goal direction + own velocity + 3 nearest obstacle velocities (34-D) |
| Action | continuous `[vx, vy]` |
| Reward | `+10` goal, `−10` collision, `+0.3·Δdistance`, `−0.02`/step, proximity penalty, action-smoothing penalty |
| Training | 5-stage curriculum, 0 → 3 → 3 → 6 → 10 obstacles, ~3.9M steps |
| Evaluation | 200 episodes, deterministic policy |

**The world, and 50 evaluation episodes on it** (green = success, red = collision):

![Baseline environment and trajectories, N=3](../../../rl-robot-navigation/results/figures/trajectories/e1/trajectories_overview_obs3_spd1.0.png)

A 10 × 10 arena, five fixed rectangles, N circular obstacles drifting and bouncing,
a random start and a random goal every episode.

**Why this configuration:** it is deliberately the closest thing to our target
setting — continuous 2D, holonomic `[vx, vy]`, LiDAR, goal navigation, obstacle
avoidance, PPO, curriculum, static *and* moving obstacles.

---

## 4. Baseline results

### Obstacle density is the binding variable

| Obstacles (speed 1.0) | Success | Collision |
|---|---|---|
| N = 3 | **86.5 %** | 13.5 % |
| N = 6 *(training condition)* | 72.0 % | 28.0 % |
| N = 10 | 67.0 % | 33.0 % |

![E1 — effect of obstacle density](../../../rl-robot-navigation/results/figures/e1_metrics.png)

Note the right-hand panel: **episode length is flat at ~5 steps** across every
density. The agent is not compensating for crowding by slowing down or detouring —
there is nowhere to detour *to*. Hold on to that; §5 depends on it.

### Obstacle *speed* barely matters

| Speed (N = 6) | Success |
|---|---|
| 0.5 | 80.5 % |
| 1.0 | 72.0 % |
| 1.5 | 74.5 % |

Only ~8 pp separates the best and worst — and the ordering is not even monotonic:
the *fastest* obstacles are easier than the training speed. Once the LiDAR can see
an obstacle at all, how many there are matters far more than how fast they move.

### Unseen configurations — the policy transfers, then degrades

| N / speed | Success |
|---|---|
| 5 / 0.8 | 81.5 % |
| 7 / 1.0 | 73.0 % |
| 9 / 1.3 | 67.0 % |
| 12 / 2.0 | 55.5 % |
| 15 / 0.3 | 60.5 % |

![E3 — generalization to unseen configurations](../../../rl-robot-navigation/results/figures/e3_metrics.png)

*Presenter note: ignore the dashed "training config baseline (8%)" line on that
plot — it is a stale annotation. The actual training configuration (N=6, speed 1.0)
scores 72 %.*

### Dense shaping is what makes it work at all

| Variant (N=6, speed 1.0) | Success |
|---|---|
| With reward shaping | **72.0 %** |
| Without reward shaping | 29.5 % |

![E4 — reward shaping ablation](../../../rl-robot-navigation/results/figures/e4_metrics.png)

A **42.5 pp** gap from the shaping terms alone — same architecture, same budget,
same curriculum. This is the single most important number on the baseline slide,
because it is what §10 takes away when we move to sparse reward.

**The picture in one column:**

```text
Few obstacles    →  86.5 %   strong
Training density →  72.0 %   solid
Many obstacles   →  67.0 %   degrading
Very dense       →  55–60 %  reactive PPO starts to struggle
```

**The same 50 episodes, N=3 against N=10** — identical starts and goals, only the
obstacle count differs:

| N = 3 → 45 success / 5 collision | N = 10 → 37 success / 13 collision |
|---|---|
| ![N=3](../../../rl-robot-navigation/results/figures/trajectories/e1/trajectories_overview_obs3_spd1.0.png) | ![N=10](../../../rl-robot-navigation/results/figures/trajectories/e1/trajectories_overview_obs10_spd1.0.png) |

The routes barely change. What changes is how often a drifting obstacle lands on
one of them.

A single collision episode at N=10 shows the dominant failure directly:

![Collision episode at N=10](../../../rl-robot-navigation/results/figures/trajectories/e1/trajectory_collision_obs10_spd1.0.png)

> 📌 **Takeaway.** PPO + local LiDAR **does** solve continuous 2D obstacle
> navigation, given a useful dense reward. Performance decays smoothly with
> obstacle density, and the dominant failure is being boxed in with no escape —
> avoiding one obstacle steers you into the next.

---

## 5. What the baseline does *not* establish

This is the important slide, and the reason Week 3 exists.

The baseline world is **short-horizon and open**:

| Property | Baseline value | Consequence |
|---|---|---|
| World | 10 × 10, no maze topology | no dead ends, no decoys |
| Agent step | up to 1.0 unit/step | goal is ~5–10 steps away |
| Measured episode length | **≈ 4.5 – 5.7 steps** | credit assignment is trivial |
| Truncation rate | **0.0 %** across every configuration | nothing ever "gets lost" |
| Reward | dense, Euclidean progress | always points the right way |

So the baseline proves **reactive obstacle avoidance under a helpful reward**.
It says nothing about:

* long-horizon navigation (hundreds of steps),
* maze topology, dead ends, decoy corridors,
* sparse reward,
* transfer to *unseen maze layouts* (only obstacle count/speed changed — the map did not).

> 📌 Everything in Week 3 attacks exactly those four gaps.

*(Small honesty note: the numbers and plots above come from the saved per-config
evaluations. An earlier write-up of the same experiments reports values differing
by up to ~5 pp — e.g. 62.0 % rather than 67.0 % at N=10. Single model, single
evaluation run, 200 episodes: treat differences under ~5 pp as noise, and quote the
plots, since those are what the audience can see.)*

The training curves make the short-horizon point visually — the whole ladder is
resolved in a few million steps because each episode is a handful of decisions:

![E1 training curves](../../../rl-robot-navigation/results/figures/e1_training_curves.png)

---

## 6. Our Week 3 environment

We moved to **PointMaze** (MuJoCo, gymnasium-robotics) — same holonomic 2-D
continuous control, but a genuinely harder problem:

| | Baseline | Week 3 |
|---|---|---|
| Physics | direct velocity | force-controlled double integrator, 100 Hz |
| Horizon | ~5 steps | **250 – 800 steps** |
| Geometry | scattered obstacles | mazes: corridors, dead ends, decoys |
| Reward | dense shaped | sparse *or* dense — a variable we control |
| Evaluation | 200 episodes | 500 deterministic episodes, 3–5 seeds |

Three hand-built maps, deliberately **matched on straight-line distance** so that
only the *structure* varies:

| Map | Detour ratio | Worst decoy |
|---|---|---|
| easy | 1.08× | none (open room) |
| medium | 1.19× | 1.6× trap |
| **hard** | 1.17× | **5.3× trap** |

The hard maze has a top corridor where walking *deeper into the dead end*
**monotonically decreases straight-line distance to the goal**. Escaping costs five
cells of *increasing* apparent progress. It is a purpose-built trap for
distance-based reward.

---

## 7. The Week 3 experiment ladder

```mermaid
flowchart TD
    A["PPO + dense Euclidean reward"] --> B["PPO + dense Geodesic reward"]
    A --> C["PPO + terminal Euclidean reward"]
    A --> D["PPO-SR<br/>(Sibling Rivalry)"]
    A --> E["Sparse reward PPO"]
    D --> F["BC → PPO-SR"]
    E --> F
    F --> G["BC → PPO-SR + LiDAR<br/>on unseen mazes"]
```

One sentence each:

* **Euclidean dense** — the baseline recipe, transplanted onto real mazes.
* **Geodesic dense** — replace straight-line distance with *actual path distance*.
* **Sparse** — no shaping at all; the honest formulation of the task.
* **PPO-SR** — self-balancing shaped reward that needs no map knowledge.
* **BC** — give the agent demonstrations instead of asking it to discover routes.
* **+ LiDAR / many maps** — can any of it transfer to a maze never seen?

> ⚠️ **Terminology.** In this project **PPO-SR = PPO + Sibling Rivalry**
> (Trott et al., NeurIPS 2019) — *not* successor representations.

---

## 8. Dense Euclidean reward

> *"Move closer to the goal → get reward."*

Easy to learn, because every single step carries signal. This is why the baseline
worked, and why it works here too — **until the geometry disagrees with the metric**.

**Our results** (5 seeds, 500 deterministic episodes):

| Map | Success | Collision (per step) |
|---|---|---|
| easy | **0.995 ± 0.010** | 0.084 |
| medium | **0.955 ± 0.042** | 0.320 |
| **hard** | **0.050 ± 0.076** | 0.743 |

**On easy and medium it is excellent. On hard it collapses to near-zero.**

Failure mode, verified in trajectory replays: the policy walks into the decoy
corridor, parks at the tip where straight-line distance is minimised, and stays
there for the rest of the episode. This is precisely the failure Trott et al.
describe, reproduced on our environment.

---

## 9. Dense Geodesic reward

Euclidean distance is a *lie* whenever a wall is in the way:

```text
   S ─────────────── G      Euclidean says: "you are close!"

   but a wall blocks it:

   S ─────┐
          │                 Geodesic says: "you are far —
          └──────────── G    the real path goes around"
```

We built a shortest-path (Dijkstra) distance field over the free space and rewarded
**progress in geodesic distance** instead of Euclidean.

| Map | Geodesic | *(Euclidean dense)* |
|---|---|---|
| easy | 0.860 ± 0.120 | *0.995* |
| medium | 0.705 ± 0.263 | *0.955* |
| **hard** | **0.977 ± 0.046** | *0.050* |

> 📌 **Geodesic reward completely solves the decoy: 0.050 → 0.977.**
> It also *costs* success on easy and medium, where the Euclidean signal was
> already correct and the geodesic field's coarse discretisation only adds noise.

**The catch, stated plainly:** the geodesic field requires reading the maze
geometry. It is a privileged signal. It tells us *the trap is a reward-geometry
problem*, but it is not a method that generalises to an unknown map.

*(A separate geodesic reward wrapper for the constrained PointMaze track —
`envs/shaping.py` — was designed but is **not built**. The geodesic results above
come from the Sibling-Rivalry reward ladder, `ppo_sr/rewards.py`, which is
implemented and tested.)*

---

## 10. Sparse reward — the honest formulation

```text
   step 1 … step 249 :  reward = 0
   reaching the goal :  reward = 1
```

PPO now has almost no information about which actions were useful. On a 250–800
step horizon, a single scalar at the end must explain hundreds of decisions.

**Our sparse-reward PPO results** (stock PointMaze layouts, 1M steps, 3 seeds):

| Map | Success | Random policy |
|---|---|---|
| Open | 0.989 ± 0.020 | — |
| Medium | 0.400 ± 0.115 | 0.140 |
| Large | 0.381 ± 0.215 | 0.106 |

> 📌 Open is **solved**. Medium and Large are not.
> That localises the failure to **maze topology and exploration**, not to
> continuous control and not to PPO's action space.

Note the seed spread on Large (±0.215) is **larger than the gap to random**. Any
single-seed number here would be meaningless.

For reference, a strong dense-reward off-policy method (SAC + HER on the
environment's own `exp(−d)` reward, 150k steps) reaches 0.797 ± 0.022 on Medium and
0.524 ± 0.018 on Large — better than sparse PPO everywhere, but degrading with maze
difficulty for the same Euclidean reason as §8. *(Caveat: that ladder confounds
difficulty with episode budget — a fixed 150k steps buys 500 / 248 / 184 episodes
across the three maps.)*

---

## 11. PPO-SR — Sibling Rivalry

Sibling Rivalry runs **two rollouts from the same start**, and rewards the agent for
ending up *far from its sibling* while still heading for the goal:

```text
              ┌── sibling A ──► terminal state s_A
   start ●────┤
              └── sibling B ──► terminal state s_B

   reward ≈ min(0, −d(s_T, goal) + d(s_T, s_sibling))
```

The sibling's terminal state acts as an **anti-goal**: if both rollouts park in the
same dead end, neither is rewarded for it. It needs **no map knowledge** — only the
distances it already computes.

| Map | PPO-SR | Euclidean dense | Geodesic |
|---|---|---|---|
| easy | 0.995 ± 0.007 | 0.995 | 0.860 |
| medium | 0.968 ± 0.064 | 0.955 | 0.705 |
| **hard** | **0.792 ± 0.396** | 0.050 | 0.977 |

> 📌 **SR recovers most of the decoy escape without privileged geometry** —
> 4 of 5 seeds escape the corridor. The 5th does not, which is why σ = 0.396.
> Geodesic is better on hard, but geodesic *knows the maze*.

For completeness, a terminal (non-shaped) Euclidean reward scores 0.995 / 1.000 /
0.400 — the medium maze is solvable without dense shaping; the hard maze is not.

---

## 12. Behavioural Cloning

> Instead of forcing PPO to *discover* a route through exploration, show it one.

Our demonstrator is a **geometric planner**: Dijkstra cost-to-go on an occupancy
grid with clearance folded into the edge cost, tracked by pure-pursuit + velocity
PD. It solves every map at **1.000 success, 0.000 collisions**. BC then trains the
*unmodified* PPO actor-critic on those demonstrations, so the checkpoint drops
straight into PPO.

**BC alone, with zero environment interaction:**

| Map | BC | best 1.5M-step RL arm |
|---|---|---|
| medium | 0.935 ± 0.023 | 0.968 (PPO-SR) |
| **hard** | **1.000 ± 0.000** | 0.792 (PPO-SR) |

100 planner episodes (~40 s of planning) + ~2 min of cloning beats 1.5M environment
steps on the map the RL arms find hardest.

**BC + PPO-SR (Track A — same 8-D observation, fixed maps):**

| medium | Success | Collision/step | Min clearance | Steps to 50 % |
|---|---|---|---|---|
| PPO-SR | 0.968 ± 0.064 | 0.412 | 0.075 | 132k |
| **BC → PPO-SR** | **0.986 ± 0.020** | **0.047** | 0.102 | **4k** |

On medium this is the result the experiment was built to find: **success up, seed
spread down 3×, 8.8× fewer collision-steps, 33× faster to 50 %.**

On hard it is a different story:

| hard | Success | Collision/step |
|---|---|---|
| BC only | **1.000** | **0.000** |
| BC → PPO-SR | 0.804 ± 0.242 | 0.259 |
| BC → PPO (no SR) | 0.447 ± 0.052 | 0.581 |
| PPO-SR | 0.792 ± 0.396 | 0.293 |

Two findings, both robust:

1. **RL fine-tuning degrades a good BC policy on hard maps** (1.000 → 0.804).
   This is *offline→online collapse*, a documented failure mode — not a novel
   result of ours.
2. **Sibling Rivalry is what stops PPO from demolishing it**: from the *identical*
   initialisation, SR retains 1.8× the success and less than half the collision
   rate of plain PPO (0.804 vs 0.447).

---

## 13. Does any of it generalise? (LiDAR + 30 mazes)

Track A never tested generalisation, because its 8-D observation contains **no
obstacle information at all** — the only way it can represent "there is a wall here"
is by memorising a position. A one-map policy scores **0.095** on a different map,
*below* the 0.106 random baseline.

So Track B changed two things: **+16 LiDAR wall-ranging rays** (8-D → 24-D) and
**20 training mazes** instead of 1. Evaluation: 500 episodes on **5 mazes no policy
ever trained on**, 3 seeds, 3M steps.

| Method (unseen mazes) | Success | Collision/step | Min clearance |
|---|---|---|---|
| PPO + LiDAR (scratch) | 0.669 ± 0.036 | 0.404 | 0.095 |
| **PPO-SR + LiDAR (scratch)** | **0.718 ± 0.049** | 0.360 | 0.078 |
| BC → PPO + LiDAR | 0.660 ± 0.019 | 0.056 | 0.163 |
| BC → PPO-SR + LiDAR | 0.585 ± 0.044 | 0.085 | 0.138 |
| **BC only (0 env steps)** | 0.625 | **0.038** | **0.163** |
| *planner (upper bound)* | *1.000* | *0.000* | *0.295* |

### The cleanest ablation of the week

Holding maps, demonstrations, seeds and actions **exactly** constant and only
changing what the policy may see:

| BC arm | Obs | Maps | Success | Collision/step |
|---|---|---|---|---|
| Track A policy | 8-D | 1 | 0.149 | 0.419 |
| ablation | 8-D | 20 | 0.500 | 0.265 |
| Track B | **24-D** | 20 | **0.625** | **0.038** |

```text
+19 maps  →  +0.351 success,  −37 % collision
+16 rays  →  +0.125 success,  −86 % collision
```

> 📌 **Map diversity buys goal-reaching. The ray channel buys safety.**
> Reporting only "Track A vs Track B" would have let either be credited with the
> whole effect.

And the most robust pattern in the table: **every BC-initialised arm sits at
0.038–0.085 collision/step; every from-scratch arm sits at 0.360–0.404.** A 5–10×
safety separation that 3M steps of online RL does not erase.

---

## 14. Results comparison — one table

Different rows come from different tracks; the **Setting** column says which.
Do not read down the column as a single leaderboard.

| Approach | Reward | Setting | Main observation |
|---|---|---|---|
| PPO + 24-ray LiDAR | dense shaped | baseline, open world, N obstacles | 86.5 % → 67 % as density rises; shaping is worth +42.5 pp |
| PPO | Euclidean dense | 3 fixed mazes | 0.995 / 0.955 / **0.050** — collapses on the decoy maze |
| PPO | geodesic dense | 3 fixed mazes | **0.977** on hard; costs success on easy/medium; needs the map |
| PPO | sparse | stock PointMaze | Open 0.989; Medium 0.400 ± 0.115; Large 0.381 ± 0.215 |
| PPO-SR | SR (self-balancing) | 3 fixed mazes | 0.792 ± 0.396 on hard, **without** map knowledge |
| BC only | — (demos) | 3 fixed mazes | 1.000 on hard, **0 env steps** |
| BC → PPO-SR | SR | 3 fixed mazes | medium **0.986**, best of the week; hard 0.804 (below BC) |
| PPO-SR + LiDAR | SR | **5 unseen mazes** | **0.718** — best success on unseen maps |
| BC → PPO(-SR) + LiDAR | SR / sparse | **5 unseen mazes** | 0.585–0.660 success, but **4–5× fewer collisions** |

---

## 15. What we learned

### ✅ What works

* **PPO solves continuous 2D obstacle avoidance** when the reward is informative —
  demonstrated in both the open baseline and the easy/medium mazes.
* **LiDAR is enough for reactive avoidance**, and — measured cleanly — it is the
  component that buys *safety*: −86 % collision-steps, +87 % clearance.
* **Reward geometry matters more than reward density.** Geodesic progress turns the
  hardest map from 0.050 to 0.977.
* **Sibling Rivalry recovers most of that without privileged geometry** (0.050 → 0.792).
* **Demonstrations are the strongest single lever we have.** BC beats 1.5M-step RL
  on the hardest map with zero environment interaction, and cuts collisions 5–10×
  everywhere — a margin online RL never erases.
* **Training-map diversity is what generalises.** 1 map → 20 maps is +0.351 success
  on unseen mazes.

### ⚠️ What becomes difficult

* **Decoy corridors and dead ends** break Euclidean shaping completely.
* **Sparse reward at long horizons** — 0.400 / 0.381, with seed spread wider than
  the gap to random.
* **Online RL degrades a good BC policy** on hard topologies (1.000 → 0.804 with SR,
  → 0.447 without). SR mitigates it; nothing we tried removes it.
* **Generalisation is bimodal and unreliable.** Per-seed on hard: 0.458, 0.562,
  1.000, 1.000, 1.000. Means hide this.
* **Nothing is close to the ceiling.** The planner is 1.000 / 0.000 on the unseen
  mazes; our best learned policy is 0.718 with a 0.36 collision rate.

### 🐞 Implementation lessons (each one silently produced plausible numbers)

| Bug | Symptom | Lesson |
|---|---|---|
| `bc/train.py` hardcoded `env_kwargs = {"continuing_task": False}` | discarded the dataset's `maze_map` and horizon → every BC checkpoint was **evaluated on the wrong maze** at the wrong horizon, with a perfectly plausible success rate | **fixed** — dataset metadata now carries `env_kwargs` and is layered on top; regression-tested |
| Lagrangian buffers built from shared kwargs missing `action_dtype` | actions truncated to `torch.long` → mostly exactly 0; looked exactly like a mis-tuned dual step size | 16 formula-level tests missed it because none ran the training loop |
| `--drop-lidar` ablation aborted mid-edit | two arms agreed to 3 decimal places on *every* metric | agreement that good is a bug, not a result |
| Maze validator rejected whole mazes on one bad pair | 99 % of candidate mazes discarded (acceptance 0.8 % → 64 % after fix) | — |

> The BC one is the most instructive: it did not crash, did not warn, and produced
> numbers you would happily put on a slide.

---

## 16. Current status

```text
Baseline PPO + LiDAR (open world, dense)      ✓  complete, 200-episode eval
Dense Euclidean on mazes                      ✓  5 seeds × 500 episodes
Dense Geodesic on mazes                       ✓  5 seeds × 500 episodes
Sparse PPO                                    ✓  3 seeds, stock PointMaze layouts
PPO-SR (Sibling Rivalry)                      ✓  5 seeds × 500 episodes
BC from geometric planner                     ✓  planner 1.000 / 0.000 on every map
BC → PPO-SR (fixed maps, Track A)             ✓  5 seeds
BC → PPO-SR + LiDAR (unseen maps, Track B)    ✓  3 seeds, 5 held-out mazes
SR ε / anti-goal ablations                    ◐  trained, evaluation not written up
Geodesic reward wrapper for constrained arm   ✗  designed, not implemented
Temporal / dynamic constraints (continuous)   ✗  not implemented
```

**Caveats to state out loud when presenting:**

* 3–5 seeds. On the hard maze the seed spread (±0.24 to ±0.40) is comparable to
  several effects being discussed.
* Track A uses **one** start and **one** goal per maze (±0.25 jitter). It is not a
  generalisation result and must never be quoted as one.
* Track A and Track B numbers are **not comparable** — different observation width,
  different question.
* Track B has one BC checkpoint, not three, so BC seed variance there is unmeasured.

---

## 17. Next step

> **Can we keep PPO's strong local obstacle avoidance while making long-horizon
> exploration in sparse-reward continuous mazes reliable?**

```text
        Standard PPO
              ↓
   Euclidean reward traps it in decoys
              ↓
   Sibling Rivalry escapes them (4/5 seeds)
   Demonstrations remove the exploration problem entirely
              ↓
   …but online RL then degrades the demonstrated policy,
     and generalisation stays bimodal
              ↓
   Week 4: make the handoff stable, and make it general
```

Concretely, ranked:

1. **Anchor the fine-tuning.** The measured failure is that PPO *walks away* from a
   good policy. A KL penalty to the BC policy is the standard remedy — it changes
   the PPO objective, which Week 3's ground rules forbade, and Week 3's evidence is
   that the restriction is now what binds.
2. **Start-state curriculum from planner trajectories** (Backplay / JSRL) — the
   highest-leverage move that leaves PPO untouched, since it only changes the reset
   distribution.
3. **Explain the bimodality.** Per-seed collapse on hard is measured and
   unexplained; more seeds plus the SR anti-goal ablation is the cheapest test.
4. **Push map diversity further.** It was the single largest generalisation lever
   found, and it is a *data* change — the planner already works on any geometry.
5. **Move the constraint work to the continuous temporal/dynamic setting**, which is
   the project's actual objective and is still untouched.

---

### Appendix — where the numbers come from

| Block | Source |
|---|---|
| §4 baseline | `rl-robot-navigation/results/RESULTS.md` + per-config JSON in `results/e1…e4/` (200 episodes each) |
| §8–§11 reward ladder | `ppo-nav/docs/ppo_sr_bc_baseline.md`, runs `sr_{easy,medium,hard}_*` (5 seeds × 500 episodes) |
| §10 sparse / SAC+HER | `ppo-nav/MD_files/week3/WEEK3_CONTINUOUS_NAVIGATION_RESULTS.md` §2–§3 |
| §12 BC / Track A | `ppo-nav/docs/ppo_sr_bc_results.md` |
| §13 Track B | `ppo-nav/docs/ppo_sr_bc_results_b.md` |
| §15 bugs | `ppo-nav/docs/ppo_sr_bc.md` §3, §11, §15; `WEEK3_CONTINUOUS_NAVIGATION_RESULTS.md` §6.1 |

**Baseline figures used above** (`../../../rl-robot-navigation/results/figures/`):
`e1_metrics.png`, `e3_metrics.png`, `e4_metrics.png`, `e1_training_curves.png`,
`trajectories/e1/trajectories_overview_obs{3,10}_spd1.0.png`,
`trajectories/e1/trajectory_collision_obs10_spd1.0.png`.

**Also available if a question demands it:** `e2_metrics.png` (speed),
`e4_training_curves.png`, `all_eval_curves.png`, and the full
`trajectories/e{1,2,3,4}/` set — success / collision / overview for every
configuration, including the hardest cases `obs12_spd2` and `obs15_spd0.3`.

**Week 3 figures to drop in** (`../../figures/`): `ppo_sr_curves.png`,
`ppo_sr_trajectories_hard.png`, `sr_bc_cases_hard_s4.png`,
`ppo_sr_test_mazes.png`, `bc_summary.png`.

> This file lives in `ppo-nav/MD_files/week3/`, and images are referenced by
> **relative path** (`../../../rl-robot-navigation/...`), so they resolve only
> while `ppo-nav/` and `rl-robot-navigation/` stay siblings and this file stays
> put. The baseline figures are **not** tracked in this repository — they live in
> the other checkout. If you export this deck, or hand it to someone without that
> checkout, copy the figure tree alongside it or the baseline images will break.
