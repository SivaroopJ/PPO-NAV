# MASTER PLAN — improving constrained GridNav without changing vanilla PPO

The full programme. `PLAN_WEEK2_FOLLOWUP.md` is the executable subset of this document
— the near-term changes, sized and ordered. Read that one to start work; read this one
for the whole map, the papers behind each stage, and the reasoning for what is
deliberately excluded.

Successor to `PLAN_Week2.md`. Results it builds on: `RESULTS_CONSTRAINTS.md` on this
branch, plus `RESULTS_PARTIAL_OBS.md` and `RESULTS_WEEK2.md`, which live on
`feat/gridnav-partial-obs` — the factorial that locates the ceiling was measured there,
which is also where Stage 1's `obs_window` code is already written and tested.

---

## Context

Week 2 built and measured 19 soft-constraint configs on 8×8 GridNav. The founding
premise held — non-terminating constraints keep `explained_variance` at 0.40–0.95
against 0.37 for terminating hazards, so the critic can fit the return — but the
**static family sits at a low ceiling**: 0.340 success for `ppo_c_static` against a
0.285 random baseline, and 0.131–0.517 across the family.

Two controls have already run, and between them they eliminate every explanation but
one.

* `gridnav_c_static_long` — the identical constraint at 2M steps and `max_steps: 64` —
  reaches 0.397 against **its own** 0.362 random baseline. That is a *smaller* margin
  than the 1M/48 run's 0.340 against 0.285. Budget is not the limit.
* The branch-4 factorial trains the identical constraint under a 5×5 egocentric window
  and reaches **0.994 success at 0.037 violations/episode** — 23× fewer. Frame
  stacking contributes +0.004, i.e. nothing, which isolates the window itself.

So the ceiling is the **observation encoding**. The full-grid encoding places forbidden
regions — resampled every episode — at absolute coordinates, forcing the policy to
learn a position-dependent map. An egocentric crop makes "forbidden cell to my left" a
single pattern meaning the same thing everywhere on the grid.

The intended outcome is a staged, measured programme that lifts the static family
toward the 0.99 the window already demonstrates, then attacks what remains — while
leaving the verified PPO implementation untouched.

---

## The boundary — what "vanilla PPO" means here

**Frozen, byte-identical:** `ppo/core.py`, `ppo/buffer.py`, `ppo/train.py`. No
Lagrangian multiplier, no cost critic, no auxiliary loss, no recurrence, no action
masking, no CNN encoder. The cleanrl line-by-line diff survives; every number in
`RESULTS.md` stays reproducible.

**In scope:** `envs/`, `configs/`, `scripts/`, and observation / reward / curriculum
design. Stages 0–2 need **no `ppo/` change at all**, because they are `GridNavConfig`
fields and the nested `env:` block already flows through `ppo/config.py::_merge`
untouched. Stages 3–4 need a small wiring addition in `ppo/utils.py::make_env`, which
is wrapper plumbing rather than algorithm; each such stage is flagged.

Observation *dimension* changes freely — `ActorCritic` already takes `obs_dim` as a
constructor argument, so a new observation shape needs no code change.

---

## Papers, grouped by the stage they inform

### Reward shaping (Stage 2 — the largest untapped lever)

| paper | why it matters here |
|---|---|
| **Ng, Harada & Russell (1999)**, *Policy Invariance Under Reward Transformations*, ICML | The theorem the repo already cites at `envs/grid_nav.py:60`. `F = γΦ(s′) − Φ(s)` leaves the optimal policy unchanged. This is what makes shaping principled rather than a hack. |
| **Wiewiora (2003)**, *Potential-Based Shaping and Q-Value Initialization are Equivalent*, JAIR | Explains *why* shaping helps: it is a value-function prior. Directly predicts `explained_variance` should rise, which is the metric to watch. |
| **Devlin & Kudenko (2012)**, *Dynamic Potential-Based Reward Shaping*, AAMAS | Extends invariance to **time-varying** `Φ(s,t)`. Required for `lockout`, `periodic` and `moving`, whose reachability changes within an episode. Without this result a time-aware potential would silently change the optimal policy. |
| **Grześ & Kudenko (2008)**, *Plan-Based Reward Shaping for RL*, IEEE IS | Using a planner's distance-to-goal as the potential — precisely the BFS-distance potential proposed in Stage 2. |
| **Trott et al. (2019)**, *Keeping Your Distance: Solving Sparse Reward Tasks Using Self-Balancing Shaped Rewards*, NeurIPS | The failure mode to guard against: distance-based shaping creating local optima near obstacles. Relevant because our forbidden regions sit between agent and goal. |

### Representation (Stage 1 — already empirically validated here)

| paper | why it matters here |
|---|---|
| **Chevalier-Boisvert et al. (2019)**, *BabyAI*, ICLR; and **Minigrid & Miniworld** (2023), NeurIPS D&B | The standard gridworld benchmark uses an **egocentric partial view** by default. Our 0.397 → 0.994 result is a rediscovery of that design choice; these are the citation and the design reference. |
| **van der Pol et al. (2020)**, *MDP Homomorphic Networks*, NeurIPS | Formalises the symmetry an egocentric view exploits, and motivates Stage 5's D4 canonicalisation. The paper's own solution is network-side (excluded), but the equivalence classes it defines can be applied env-side instead. |
| **Kaelbling, Littman & Cassandra (1998)**, *Planning and Acting in Partially Observable Stochastic Domains* | The framing for why a window makes the task a POMDP, and why an env-maintained memory plane (Stage 5) is a legitimate alternative to recurrence. |

### Exploration (Stage 3 — targets the harsh-penalty configs)

| paper | why it matters here |
|---|---|
| **Tang et al. (2017)**, *#Exploration: A Study of Count-Based Exploration for Deep RL*, NeurIPS | Simple hash-based counts; gridworlds are the regime where this is strongest and cheapest. The direct recipe for our bonus. |
| **Bellemare et al. (2016)**, *Unifying Count-Based Exploration and Intrinsic Motivation*, NeurIPS | The theory behind `1/√N(s)`, and why the bonus must be annealed to keep the final objective unbiased. |
| **Burda et al. (2019)**, *Exploration by Random Network Distillation*, ICLR | The stronger alternative if tabular counts saturate. Implementable as a reward wrapper, so still outside PPO. |
| **Ecoffet et al. (2021)**, *First Return, Then Explore* (Go-Explore), Nature | Diagnostic framing for `static_p5`, where the agent has learned to stand still — detachment and derailment describe that failure exactly. |

### Curriculum (Stage 4)

| paper | why it matters here |
|---|---|
| **Narvekar et al. (2020)**, *Curriculum Learning for RL: A Framework and Survey*, JMLR | The taxonomy; our knobs (`penalty`, `n_regions`, `region_size`) are a task-parameter curriculum in its terms. |
| **Florensa et al. (2017)**, *Reverse Curriculum Generation for RL*, CoRL | Start near the goal, expand outward. Cheap here — `reset(options={"agent": ...})` already accepts an explicit start cell. |
| **Matiisen et al. (2020)**, *Teacher-Student Curriculum Learning*, IEEE TNNLS; **Portelas et al. (2020)**, ALP-GMM, CoRL | Automatic difficulty selection from learning progress, if the hand-designed ramp underperforms. |
| **OpenAI et al. (2019)**, *Solving Rubik's Cube with a Robot Hand* (ADR) | The success-rate-triggered auto-ramp Stage 4 implements, and the source of its stability heuristics. |

### Safe RL — context for what is deliberately excluded

| paper | why it matters here |
|---|---|
| **Altman (1999)**, *Constrained Markov Decision Processes* | The CMDP formalism our penalty sweep is a crude approximation of. |
| **Ray, Achiam & Amodei (2019)**, *Benchmarking Safe Exploration in Deep RL* (Safety Gym) | The cost-channel convention this repo already follows (`info["cost"]`, `charts/episodic_cost`). |
| **Achiam et al. (2017)**, *Constrained Policy Optimization*, ICML | The principled fix our penalty sweep argues for (−0.25 → −5.0 cuts violations 40% and success 87%). **Excluded by the no-PPO-change rule** — record the motivation, do not implement. |

### Empirical hygiene (applies throughout)

**Engstrom et al. (2020)**, *Implementation Matters in Deep Policy Gradients*, ICLR ·
**Andrychowicz et al. (2021)**, *What Matters for On-Policy RL?*, ICLR ·
**Huang et al. (2022)**, *The 37 Implementation Details of PPO*, ICLR Blog Track — the
last is the source `reference/ppo_cleanrl_ref.py` derives from; consult before
attributing any result to an environment change.

---

## Stage 0 — fix the yardstick *(prerequisite, ~1 h, no training)*

`scripts/eval.py:219` reads `d0 = info["manhattan"]` and computes the oracle as
`goal_reward + step_penalty * d0`. Manhattan distance **ignores walls and forbidden
regions**, so on every constrained config the oracle assumes a straight path through
cells the agent may not enter. The oracle return is too high, and every `optimality`
figure in `RESULTS_CONSTRAINTS.md` (−0.962 for `static`, −1.127 for `static_big`) is
therefore inflated in magnitude by an unknown amount.

* Generalise the existing BFS at `envs/grid_nav.py:242` (`_goal_reachable`) into
  `_bfs_dist(blocked) -> int | None`, returning the distance rather than a bool.
  `_goal_reachable` becomes `_bfs_dist(...) is not None`, so the reachability
  resampler keeps working unchanged.
* Emit `info["shortest_path"]` from `_get_info`, computed over
  `walls | constraints.permanent_blockers()`.
* `scripts/eval.py` prefers `info["shortest_path"]`, falling back to
  `info["manhattan"]` for old checkpoints.

**Verification:** on `gridnav_c_none` (no walls, no constraints) BFS distance must
equal Manhattan distance **exactly** for every reset — a test that pins the refactor.
Then re-run `eval_sweep.py` over the existing 19 configs; no retraining needed. Expect
the optimality column to move and the success column not to.

---

## Stage 1 — egocentric + goal-relative observation *(the headline)*

Port `obs_window` from `feat/gridnav-partial-obs` into the constraint branch and add
one field it lacks.

* Merge wt4's `_crop`, `_obs_side`, `obs_window`, `obs_oob_plane` into
  `envs/grid_nav.py` (all already written and tested — 256 tests green on wt4).
* **New:** `obs_goal_vector: bool = False` — appends `(Δrow, Δcol)` normalised to
  `[−1, 1]` to the flattened observation. Without it a goal outside the window is
  simply absent, and the agent must search; with it the agent always knows the
  *direction* home while still seeing obstacles only locally. This is the piece that
  makes the representation both egocentric **and** goal-aware.
* Side benefit: observation dimension becomes `C·w² + 2`, independent of `size`. That
  closes the cross-size transfer issue listed as open in `CLAUDE.md`.

**Configs:** the 8 static-family configs re-expressed at `obs_window: 5`,
`obs_goal_vector: true`, named `gridnav_ce_*.yaml` (c-egocentric) so the originals stay
intact for comparison. 8 configs × 3 seeds × 1M steps ≈ 1.9 h at 7-wide.

**Expected:** `static` 0.340 → ~0.99 (already measured on wt4 at 2M/64; this confirms
it at 1M/48). The genuinely open questions are whether it also lifts `static_big`
(0.177), `static_p5` (0.131) and `static_bt3` (0.384) — those are *not* predicted by
the existing result and are the reason to run the whole family.

---

## Stage 2 — a constraint-aware, time-aware potential

Shaping is **already implemented and correct** — `envs/grid_nav.py:327-332` applies
`γΦ(s′) − Φ(s)` with `Φ(terminal) := 0` enforced, and `ppo/config.py` asserts
`shaping_gamma == gamma`. But `_potential()` (line 400) is `−manhattan(agent, goal)`,
and **not one of the 20 constraint configs enables it**. This is the largest
built-but-unused lever in the repo.

**2a — `Φ = −BFS distance`** over `walls | permanent_blockers()`, reusing Stage 0's
`_bfs_dist`. Add `shaping_potential: str = "manhattan" | "bfs"` so the existing
`gridnav_shaped.yaml` keeps its meaning. Manhattan is *inadmissible* here: it tells the
agent to walk straight at a forbidden region, which is precisely the local optimum
Trott et al. describe.

Cost: one BFS per step. Mitigate by caching per episode and invalidating only when the
blocker mask changes (never, for `static`).

**2b — `Φ(s,t)` for the temporal families** (Devlin & Kudenko). For `lockout` and
`periodic` the passable set changes within an episode, so the potential must be
time-indexed. Invariance still holds with `F = γΦ(s′,t′) − Φ(s,t)`, and the existing
`Φ(terminal) = 0` guard is unchanged. These are the worst-performing families in the
sweep — `lock_ep` 0.182, `periodic_6_3` 0.224 — and the ones a static potential cannot
help.

**Expected:** biggest effect on `static_p5`. A −5.0 penalty makes standing still
locally optimal; a dense potential restores a gradient toward the goal without
weakening the penalty. This is the one stage that could move the penalty sweep's Pareto
front rather than sliding along it.

**Verification — non-negotiable:** a policy-invariance test. On a small enumerable
grid, value-iterate the shaped and unshaped MDPs and assert the greedy policies match
at every state. Shaping that changes the optimal policy is a silent correctness bug,
and it is invisible in training curves.

---

## Stage 3 — count-based exploration bonus *(needs `ppo/utils.py` wiring)*

`CountBonusWrapper` in `envs/wrappers.py`: `r += β/√N(s)`, with `N` keyed on
`(agent_cell)` or `(agent_cell, constraint_phase)`, and β annealed linearly to 0 over
training so the final objective is unbiased.

**The trap, and it is a measured one in this repo.** `CLAUDE.md` records that
per-sub-env wrappers with independent statistics cost Pendulum −920 vs −213, and that
`share_obs_rms()` exists specifically to hand all sub-envs one `RunningMeanStd`. A
count table has exactly the same shape: 8 sub-envs would keep 8 disagreeing tables.
**Mirror `share_obs_rms()`** — a `share_count_table()` called from `make_vector_env`,
asserting `SyncVectorEnv` for the same reason.

Target: `static_p5` and `static_big`, where the failure looks like insufficient
exploration rather than insufficient representation. Run **after** Stage 1, so it is
measured against the lifted baseline and not credited with Stage 1's gain.

---

## Stage 4 — success-triggered curriculum *(needs `ppo/utils.py` wiring)*

`CurriculumWrapper` in `envs/wrappers.py`, ADR-style: track a running success rate over
the last *k* episodes and step the difficulty knob up at a high-water mark, down at a
low one. Knobs, in increasing order of interest: `penalty` (−0.25 → −1 → −5),
`n_regions` (1 → 3), `region_size` (1 → 2).

This is deliberately **not** checkpoint warm-starting between runs — that would need
`--init-from` in `ppo/train.py`, which is frozen. Curriculum inside a single run keeps
the boundary intact.

Same shared-state trap as Stage 3, same fix, and additionally: the curriculum state
must be excluded from the golden-hash tests, or `kind: none` reproducibility breaks.

---

## Stage 5 — deprioritised, listed for completeness

* **D4 symmetry canonicalisation** (van der Pol et al.) — rotate/reflect each
  observation into a canonical orientation and map the action back. 8× effective data,
  env-side. Risk: the action relabelling must be exact; needs a round-trip test. Likely
  partly redundant with Stage 1's egocentric view — measure before building.
* **Env-maintained memory plane** — a "visited" trace in the observation, giving memory
  without recurrence. Targets the `w=3` regime where `ev_peak` is pinned at 0.398.
  Belongs to the partial-obs branch, not the static family.

---

## Order, cost and expected value

| stage | touches `ppo/`? | compute | expected effect on the static family |
|---|---|---|---|
| 0 · BFS oracle | no | none | corrects the metric; no policy change |
| 1 · egocentric + goal vector | no | ≈ 1.9 h | **0.340 → ~0.99 on `static`**; open for the rest |
| 2a · BFS potential | no | ≈ 1.9 h | largest expected gain on `p5`, `big` |
| 2b · dynamic potential | no | ≈ 1.2 h | the only stage aimed at `lock_ep` / `periodic` |
| 3 · count bonus | `utils.py` only | ≈ 1.9 h | targets the frozen-policy configs |
| 4 · curriculum | `utils.py` only | ≈ 1.9 h | targets `p5` from a second direction |

Stages 0–2 are the priority and are fully within the strictest boundary. Run 0 → 1 → 2
in order; 3 and 4 only after 1 and 2 have been measured, so their contribution is
separable.

---

## Verification

Every stage follows the ladder the project already uses:

```bash
make test                                   # all 194 tests stay green
.venv/bin/python -m pytest tests/test_shaping.py -q          # the new spec per stage
.venv/bin/python -m ppo.train --config configs/debug.yaml    # seconds-long smoke run
```

**The golden invariant, checked at every stage.** Every new field defaults to off, and
with it off the `(obs, reward, terminated, truncated, info)` stream — including the
`np_random` draw order — must hash identically to before the change. This is what keeps
`RESULTS.md` and `RESULTS_CONSTRAINTS.md` reproducible, and it is how three of this
project's four worst defects would have been caught earlier.

Then, per stage:

```bash
.venv/bin/python scripts/sweep.py --configs 'configs/gridnav_ce_*.yaml' --seeds 1 2 3 --jobs 7
.venv/bin/python scripts/check_run.py --pattern 'runs/GridNav-v0__*ce_static__*' \
    --require charts/episodic_return --require charts/episodic_cost --all
.venv/bin/python scripts/eval_sweep.py --runs 'runs/GridNav-v0__ppo_ce_*' --episodes 500
.venv/bin/python scripts/eval.py --policy random --config-env configs/gridnav_ce_static.yaml \
    --episodes 2000 --out-json runs/random_gridnav_ce_static.json
```

Non-negotiable protocol, unchanged from Week 2 and for reasons this project measured:

* **3 seeds**, always; report the spread, not just the mean.
* **Both greedy and sampling** evaluation. Greedy livelocks on blocking constraints —
  it repeats one (state, action) pair ~40× per 48-step episode — so sampling is the
  headline metric and the gap between them is itself diagnostic.
* **A config-matched random baseline**, freshly measured. `dgc_static_k2` scoring
  exactly its own random baseline (0.328) is why this is not optional.
* `make watch CKPT=...` on at least one checkpoint per stage. Watching an agent get
  bounced and walk straight back in is worth more than any curve, and it is how the
  trigger-plane bug was found.

**Stage 2 additionally requires the policy-invariance test to pass before any training
run is launched.** A shaping term that changes the optimal policy invalidates every
comparison built on top of it, and no training curve will reveal it.
