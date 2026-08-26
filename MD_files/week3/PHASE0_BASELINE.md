# Week 3 — Phase 0: baseline verification

Answers §29 Phase 0 of the Week 3 brief: *run existing PPO on UMaze unconstrained,
UMaze constrained, and at least 2–3 additional continuous maps; confirm Week 2
behaviour.*

Measured **2026-08-23**. **No PPO, env, or config file was modified.** The only
repository additions are three new YAML configs (§3) and this report;
`git diff ppo/ envs/ tests/` is empty.

---

## 1. Does the Week 2 stack still reproduce? — yes, exactly

Two independent checks.

### 1.1 Test suite

```
381 passed, 4 warnings in 44.99s
```

**381 is the exact count the Week 2 report states.** Nothing has broken under the
current library stack (gymnasium 1.3.0, gymnasium-robotics 1.4.2, mujoco 3.11.0,
numpy 2.4.6, torch 2.13.0).

### 1.2 Week 2 checkpoints, re-evaluated today

Every Week 2 checkpoint re-scored with `scripts/eval.py`, 500 episodes, greedy
(`--deterministic`), seed 0 — the same protocol that produced the Week 2 numbers.

| config | seed | success | length | cost | return |
|---|---|---|---|---|---|
| **UMaze unconstrained** (`ppo_pointmaze_sparse`) | 1 | **1.000** | 49.6 | 0.000 | 1.000 |
| | 2 | **1.000** | 49.6 | 0.000 | 1.000 |
| | 3 | **1.000** | 49.0 | 0.000 | 1.000 |
| | **mean** | **1.000** | | | |
| **UMaze constrained, wedge** (`ppo_pmc_wedge`) | 1 | 0.108 | 271.7 | 0.904 | −0.796 |
| | 2 | 0.282 | 234.7 | 0.932 | −0.650 |
| | 3 | 0.346 | 218.6 | 0.910 | −0.564 |
| | **mean** | **0.245** | | | |
| **UMaze constrained, all-walls** (`ppo_pmg_allwalls`) | 1 | **1.000** | 47.0 | 4.564 | 0.982 |
| | 2 | **1.000** | 45.7 | 4.036 | 0.985 |
| | 3 | 0.564 | 157.4 | 5.832 | 0.542 |
| | **mean** | **0.855** | | | |

Against the Week 2 report:

| quantity | Week 2 reported | re-measured | verdict |
|---|---|---|---|
| Stage 0 unconstrained | 1.000 all seeds, 50 steps | 1.000 all seeds, 49–50 steps | ✓ |
| wedge (Stage 1, binary −1.0) | 0.249 | 0.245 | ✓ |
| all-walls 0.25, mean success | 0.855 | 0.855 | ✓ **exact** |
| all-walls per seed | 1.000 / 1.000 / 0.566 | 1.000 / 1.000 / 0.564 | ✓ |
| all-walls wall-hugging | 1.0% | 1.4% (seed 1) | ✓ |

**Week 2 behaviour is confirmed.** The residual differences (0.245 vs 0.249,
0.564 vs 0.566) are at the scale of 500-episode sampling noise on a single-env
evaluator, not drift.

Two Week 2 findings that Phase 0 therefore inherits as established:

* **The bimodal seed basin is real and still there.** `all_walls` seed 3 sits at
  0.564 while seeds 1 and 2 are perfect — the failure that Week 2 §9 named as the
  open problem, and that Week 3 Q13 asks whether BC/architecture can remove.
* **UMaze unconstrained has no headroom** (1.000 on every seed). Week 2 §9 flagged
  this as a discrimination problem; §2 below is the direct response.

---

## 2. Random baselines on the new maps

Required before any "beat random" claim (CLAUDE.md: *measure, do not assume*).
`scripts/eval.py --policy random`, 500 episodes, `continuing_task: false`.

| map | random success | mean length | library time limit |
|---|---|---|---|
| UMaze (Week 2) | 0.231 | — | 300 |
| Open | 0.182 | 279.4 | 300 |
| Medium | 0.140 | 550.3 | 600 |
| Large | 0.106 | 755.3 | 800 |

Random success falls monotonically with maze size, as expected.

---

## 3. The three additional maps

`gymnasium-robotics` 1.4.2 ships three further PointMaze layouts, all used here
**unmodified** — no custom geometry, so nothing about them is tuned to make a
point:

| map | grid | free cells | (reset, goal) pairs | time limit | why this one |
|---|---|---|---|---|---|
| UMaze | 5×5 | 7 | 49 | 300 | Week 2 regression baseline (Family A) |
| **Open** | 5×7 | 15 | 225 | 300 | No interior walls — isolates "reach an arbitrary goal" from "navigate geometry" |
| **Medium** | 8×8 | 26 | 676 | 600 | Genuine multi-room maze with narrow passages (Family D) |
| **Large** | 9×12 | 46 | 2,116 | 800 | Long-horizon, many routes (Family G) |

The free cells of UMaze form a **path graph** (Week 2 measured this — it is why
whole-cell constraint regions are impossible there). Medium and Large do not, so
multiple routes exist between many pairs — which is the property §18 Family G
wants, and the property that makes "does the policy understand constraints or
memorise a route?" answerable.

`configs/pointmaze_m_open.yaml`, `_medium.yaml`, `_large.yaml` each change
**exactly one field** against the verified `configs/pointmaze_sparse.yaml`:

```
diff vs pointmaze_sparse.yaml
  open    : ['env_id', 'exp_name']
  medium  : ['env_id', 'exp_name']
  large   : ['env_id', 'exp_name']
```

Budget is held at **1M steps, 3 seeds**, identical to UMaze. Holding the step
budget fixed is what §9 of the brief requires for later BC-vs-random-init
comparisons to be attributable. If 1M proves insufficient on Large, **that is a
Phase 0 result, not a problem to tune away.**

*Results: §4 below.*

---

## 4. Results on the additional maps

3 seeds × 1M steps each, 46.1 min wall clock at 6-way parallelism, git `e90b34d`.
Evaluated at 500 episodes, greedy **and** sampling (the project always measures
both: when sampling beats greedy, exploration noise is load-bearing for task
completion, which means the policy has not learned the task).

| map | seed | greedy | sampling | length | median clearance | wall-hugging |
|---|---|---|---|---|---|---|
| **Open** | 1 | **1.000** | 1.000 | 42.5 | 0.756 | 1.4% |
| | 2 | **1.000** | 1.000 | 42.6 | 0.761 | 1.4% |
| | 3 | 0.966 | 0.956 | 89.8 | 0.630 | 12.7% |
| | **mean** | **0.989** | 0.985 | | | |
| **Medium** | 1 | 0.432 | 0.454 | 393.7 | 0.104 | 63.3% |
| | 2 | 0.272 | 0.270 | 483.2 | 0.103 | 76.7% |
| | 3 | 0.496 | 0.506 | 386.4 | 0.104 | 63.2% |
| | **mean** | **0.400** | 0.410 | | | |
| **Large** | 1 | 0.254 | 0.294 | 657.0 | 0.103 | 82.6% |
| | 2 | 0.260 | 0.268 | 642.4 | 0.103 | 84.7% |
| | 3 | **0.630** | 0.640 | 434.6 | 0.104 | 70.6% |
| | **mean** | **0.381** | 0.401 | | | |

Robustness summary (§21):

| map | mean | std | min seed | random | beats random? |
|---|---|---|---|---|---|
| UMaze | 1.000 | 0.000 | 1.000 | 0.231 | yes, saturated |
| Open | 0.989 | 0.016 | 0.966 | 0.182 | yes, saturated |
| Medium | 0.400 | 0.094 | 0.272 | 0.140 | yes, **2.9×** |
| Large | 0.381 | 0.176 | 0.254 | 0.106 | yes, **3.6×** |

### 4.1 Q14 answered: UMaze *and* Open are too easy; Medium and Large are not

Week 2 §9 suspected UMaze was too easy to discriminate methods. Confirmed, and
Open is the same — both saturate. **Medium and Large leave 0.60 and 0.62 of
headroom respectively**, while still clearly beating random (2.9× and 3.6×).

They are therefore the maps on which a BC-vs-random-init comparison can actually
show a difference, and Phase 3's headline experiment should be run on them rather
than on UMaze alone. UMaze stays as the regression baseline it was designated to
be, not as the discriminating benchmark.

### 4.2 The unexpected result: wall-hugging is not constraint-induced

Week 2's central continuous finding was that a penalty on the wedge produced
pathological wall-hugging (90.9% of steps), and §5–6 of that report worked through
penalty magnitude, penalty shape and constraint geometry looking for the cause.

**These runs have no constraint at all** — `cconstraint.kind` is `none` and every
measured cost is exactly 0.000. And they hug walls anyway, at 63–85%.

The obvious objection is geometric: Medium and Large are far more wall-dense than
UMaze, so *any* policy would show lower clearance there. The random baseline
settles it, because it runs on identical geometry through the identical evaluator:

| map | random clearance | trained clearance | random hugging | trained hugging | direction |
|---|---|---|---|---|---|
| Open (solved) | 0.452 | **0.756** | 16.7% | **1.4%** | trained moves **away** from walls |
| Medium (unsolved) | 0.253 | **0.103** | 26.9% | **63–77%** | trained moves **toward** walls |
| Large (unsolved) | 0.239 | **0.103** | 28.2% | **71–85%** | trained moves **toward** walls |

**Observed:** on the map it solves, PPO ends up with *more* clearance than random
(0.756 vs 0.452) and almost no hugging (1.4% vs 16.7%). On the maps it fails, PPO
ends up with *less* clearance than random (0.103 vs ~0.25) and two to three times
the hugging. Geometry is held constant within each row, so wall density does not
explain the reversal.

**Interpretation (not a measured fact):** wall-hugging looks like a signature of
*failure to master a maze*, not a specific artifact of a constraint penalty. A
policy that has not learned the route appears to fall back on following a
surface. If that reading is right, Week 2 §5's search for the cause inside the
penalty specification was looking in the wrong place — the penalty may have been
revealing the failure mode rather than creating it.

**This hypothesis was tested in §7 and NOT confirmed.** The SB3 oracle was run on
Medium and Large precisely to settle it. It hugs walls just as hard (0.103
clearance, 74–80%) — and it also fails to solve the maps, so it cannot serve as
the "successful policy" the comparison needed. §7 records what the test did and
did not establish; the causal reading above remains unproven and should not be
quoted as a finding.

Note the recurring value **0.103**: it is exactly the clearance Week 2 recorded for
its *constrained* UMaze failure cases (§5, §6 tables). The same number arising here
with no constraint present is what prompted this check.

### 4.3 The seed basin is present without any constraint

Large has seed spread 0.254 / 0.260 / **0.630** — std 0.176, the largest in the
project so far. Week 2 §9 characterised the bimodal basin as the open problem and
located it in constrained runs; it appears here in a completely unconstrained
task. This strengthens Week 2's own retraction in §5 (Phase C): the basin is an
**optimisation** phenomenon, not a reward-specification one.

Q13 — "does BC reduce the seed-dependent basins?" — now has a clean, unconstrained
test bed with a large effect to move.

### 4.4 Sampling ≥ greedy on exactly the unsolved maps

| map | greedy | sampling | Δ |
|---|---|---|---|
| Open | 0.989 | 0.985 | −0.004 |
| Medium | 0.400 | 0.410 | **+0.010** |
| Large | 0.381 | 0.401 | **+0.020** |

The project treats sampling > greedy as a diagnostic that the policy has not
learned to complete the task (RESULTS.md §3, RESULTS_POINTMAZE.md §4). It holds
here and it separates the two saturated maps from the two unsolved ones,
independently of the success numbers.

### 4.5 Was 1M steps enough?

**No, and that is reported rather than tuned away.** Medium and Large are at 0.400
and 0.381 with a 1M budget. The budget was deliberately held at UMaze's value so
that later BC-vs-random-init comparisons are attributable (§9 of the brief
requires identical PPO step counts across arms).

Note the episode-count asymmetry this creates: a solved UMaze episode is ~50 steps,
so 1M steps is ~20,000 episodes; a failing Large episode runs to its 800-step limit,
so 1M steps is as few as ~1,250 episodes. **The harder maps get an order of
magnitude less task diversity from the same step budget** — which is itself an
argument for demonstration data, since BC decouples "how many tasks has the policy
seen" from "how many env steps has PPO spent".

---

## 5. What Phase 0 establishes for the rest of Week 3

1. **The Week 2 stack reproduces exactly** — 381 tests, and all three re-evaluated
   UMaze configs match to sampling noise. Week 2's numbers can be quoted.
2. **UMaze and Open are saturated; Medium and Large are the discriminating
   benchmarks.** Phase 3's BC→PPO headline should run on Medium and Large.
3. **Wall-hugging is not specific to our implementation or to constrained tasks** —
   the SB3 oracle does it too (§7). Whether it *causes* failure or merely
   accompanies it is still open; the oracle test could not separate the two.
4. **The seed basin exists without constraints**, giving Q13 a clean test bed.
5. **1M steps does not solve Medium or Large**, so there is real headroom for BC
   to demonstrate an effect — the precondition for Phase 3 to be meaningful.

6. **Our PPO matches the SB3 oracle on both new maps** (§7), so the plateau is a
   property of PPO on this task rather than a defect in our implementation.

### Immediate next step, before Phase 1

**The oracle is not usable as a demonstration source on these maps** — it scores
0.433 and 0.282, so most of its trajectories are failures. Phase 1 needs a
different generator. See §7.4.

---

## 6. Reproduction

```bash
# 1. verify the Week 2 stack
make test                                    # expect 381 passed
python scripts/eval.py --policy checkpoint \
  --checkpoint runs/PointMaze_UMaze-v3__ppo_pointmaze_sparse__1__1787043563/model.pt \
  --episodes 500 --deterministic --seed 0

# 2. random baselines on the new maps
python scripts/eval.py --policy random --env-id PointMaze_Medium-v3 \
  --env-kwargs continuing_task False --episodes 500 --seed 0

# 3. the Phase 0 sweep (46 min at 6-way parallelism)
python scripts/sweep.py --configs 'configs/pointmaze_m_*.yaml' --seeds 1 2 3 --jobs 6 \
  --out runs/sweep_week3_phase0.json
python scripts/eval_sweep.py --runs 'runs/*pm3_*'
```

Manifest: `runs/sweep_week3_phase0.json`. Git commit `e90b34d`.
Configs added: `configs/pointmaze_m_{open,medium,large}.yaml`.
**No file under `ppo/`, `envs/` or `tests/` was modified.**

---

## 7. The SB3 oracle on Medium and Large

Run to settle §4.2. 3 seeds × 1M steps, 28.3 min at 6-way parallelism, via
`scripts/sweep.py --trainer sb3` so the hyperparameters are translated by code
rather than by hand. Verified before trusting the result: SB3 received minibatch
64 (= batch 2048 / 32 — passing the rollout batch instead is the documented trap
that would give it 4× fewer gradient steps), the identical 1M budget,
`continuing_task: False`, and `vecnormalize.pkl` was written for all six runs and
applied at evaluation. Without those statistics the oracle is fed raw observations
and scores garbage, which would have *appeared* to confirm §4.2.

| map | seed | oracle greedy | oracle sampling | length | clearance | hugging |
|---|---|---|---|---|---|---|
| **Medium** | 1 | 0.314 | 0.308 | 452.6 | 0.103 | 82.6% |
| | 2 | **0.676** | 0.698 | 281.4 | 0.103 | 73.6% |
| | 3 | 0.308 | 0.322 | 462.3 | 0.103 | 82.9% |
| | **mean** | **0.433** | | | 0.103 | 79.7% |
| **Large** | 1 | 0.266 | 0.300 | 638.9 | 0.103 | 79.1% |
| | 2 | 0.298 | 0.290 | 625.9 | 0.103 | 73.6% |
| | 3 | 0.282 | 0.286 | 640.2 | 0.104 | 68.3% |
| | **mean** | **0.282** | | | 0.104 | 73.6% |

### 7.1 Our PPO is validated against the oracle on both new maps

| map | ours | oracle | random | verdict |
|---|---|---|---|---|
| Medium | 0.400 (std 0.094) | 0.433 (std 0.172) | 0.140 | **match** — gap 0.033, far inside seed spread |
| Large | **0.381** (std 0.176) | 0.282 (std 0.013) | 0.106 | **ours ahead**, gap 0.099 |

This is the project's core strategy doing its job: the algorithm was verified
against a known-good reference, so a plateau on a new environment is attributable
to the environment rather than to our code. **Neither implementation solves Medium
or Large at 1M steps.** The ceiling is a property of PPO on these maps.

### 7.2 §4.2's hypothesis is not confirmed — the test came back negative

I predicted the oracle would solve these maps at high clearance, which would have
established wall-hugging as a failure signature. **It did not.** The oracle hugs
at 74–80% with clearance pinned at the same 0.103, and it fails at the same rate.

What the test *did* establish:

* Wall-hugging is **not specific to our implementation** — a known-correct PPO
  does it identically.
* Wall-hugging is **not caused by a constraint penalty** — there is no constraint
  in any of these runs, and every measured cost is exactly 0.000. Week 2 §5–6
  attributed 90.9% hugging to penalty magnitude and shape; that attribution is at
  minimum incomplete.

What it **failed** to establish, and why: separating "hugging causes failure" from
"both are symptoms of an unmastered maze" needs a policy that *succeeds* on these
maps. The oracle was supposed to be that policy and is not. The test therefore
ruled out one alternative and left the main question open.

The suggestive correlation survives but stays circumstantial — corridor width is
1.0 on every PointMaze map, so these are comparable:

| policy | success | clearance | hugging |
|---|---|---|---|
| UMaze unconstrained, ours (**solved**) | 1.000 | **0.317** | 20.4% |
| Open, ours (**solved**) | 0.989 | **0.756** | 1.4% |
| Medium, ours (unsolved) | 0.400 | 0.104 | 67.7% |
| Medium, **oracle** (unsolved) | 0.433 | 0.103 | 79.7% |
| Large, ours (unsolved) | 0.381 | 0.103 | 79.3% |
| Large, **oracle** (unsolved) | 0.282 | 0.104 | 73.6% |
| random, Medium | 0.140 | 0.253 | 26.9% |

Solved policies sit at 0.32–0.76 clearance; every unsolved one sits at 0.103,
across two independent implementations. **Interpretation, still unproven:** 0.103
against a ~0.10 ball radius means contact, so an unmastered policy appears to end
up sliding along surfaces. Confirming it requires a policy that solves Medium or
Large — which is now a Week 3 deliverable rather than a Phase 0 one.

### 7.3 The seed basin appears in the oracle too

Oracle on Medium: 0.314 / **0.676** / 0.308, std **0.172** — one seed roughly
double the other two, the same bimodal signature as our Large run
(0.254 / 0.260 / 0.630).

Week 2 §9 raised the basin as the open problem and Week 2 §5 (Phase C) retracted
the reward-design explanation in favour of an optimisation one. **A known-correct
independent implementation falling into the same basin on an unconstrained task is
the strongest evidence yet for that reading.** Q13 now has a clean test bed and a
large effect to move.

### 7.4 Consequence for Phase 1: the oracle cannot be the demonstration source

This is the practical finding, and it changes the Phase 1 plan.

The brief (§6) asks for demonstrations from "an oracle/planner or another reliable
navigation policy". At 0.433 and 0.282 success, **most SB3 trajectories on these
maps are failures** — a Dataset A of "successful, constraint-satisfying,
preferably efficient" trajectories cannot be filtered out of it in useful volume,
and what survived would be biased toward the easy (reset, goal) pairs.

Options for Phase 1, in the order I would take them:

1. **Build a geometric planner** — the repo already has the pieces. GridNav has a
   BFS oracle (`info["shortest_path"]`), and `continuous_constraints.py` already
   contains an occupancy-grid BFS (`zero_cost_path_exists`) that resolves gaps of
   a few centimetres. Turning that from a boolean into a returned path, then
   tracking the waypoints with a simple controller, gives a near-optimal
   demonstrator that is *constraint-aware by construction* and works on any map.
   This is the honest analogue of the discrete BFS oracle and my recommendation.
2. **Use the oracle only where it succeeds** — keep UMaze/Open demonstrations from
   SB3 and accept that Medium/Large need option 1 anyway.
3. **Train longer to get a demonstrator** — rejected: it costs hours per map, is
   not guaranteed to converge given both implementations plateau, and a
   demonstrator that merely matches the PPO baseline teaches PPO nothing.

Option 1 also serves §17 (constraint-aware data generation) and §18 (the random
connected maps of Family E), both of which need a planner that works on geometry
it has never seen. Building it once covers all three.

### 7.5 Reproduction

```bash
python scripts/sweep.py --configs configs/pointmaze_m_medium.yaml configs/pointmaze_m_large.yaml \
  --seeds 1 2 3 --jobs 6 --trainer sb3 --out runs/sweep_week3_phase0_sb3.json

# env_id must come from the run's own config.yaml — the run-dir name cannot be
# parsed for it, since PointMaze ids themselves contain underscores.
python scripts/eval.py --policy sb3 --checkpoint runs/sb3__PointMaze_Medium-v3__1__*/model.zip \
  --env-id PointMaze_Medium-v3 --env-kwargs continuing_task False \
  --episodes 500 --seed 0 --deterministic
```

Manifest: `runs/sweep_week3_phase0_sb3.json`.
