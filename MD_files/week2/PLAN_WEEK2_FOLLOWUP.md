# PLAN — Week 2 follow-up: five changes to lift the constraint ceiling

Successor to `PLAN_Week2.md`, reading its results out of `RESULTS_CONSTRAINTS.md`.
Branch `feat/gridnav-constraints`. This is the executable subset of
`PLAN_MASTER_WEEK2.md`; read that one for the whole map and the full reading list.

**Scope discipline:** this is deliberately small. Five changes, four of which touch no
PPO code at all, and several of which are mostly *enabling code that already exists and
is already tested*. Changes 1–3 are the priority; 4 and 5 extend them to the families
they do not reach. Larger ideas are listed at the bottom under "not yet", with the
reason each is deferred.

---

## 0. Why — the ceiling is the observation, and we know that by measurement

The static constraint family sits at 0.131–0.517 success, with the headline config
`ppo_c_static` at **0.340** against a 0.285 random baseline. Two controls have already
run, and between them they eliminate every explanation except one.

| control | result | what it rules out |
|---|---|---|
| `gridnav_c_static_long` — same constraint at 2M steps, `max_steps: 64` | 0.397 success against **its own** 0.362 random baseline — a *smaller* margin than the 1M/48 run's 0.340 vs 0.285 | training budget, episode length |
| branch-4 factorial — same constraint, 5×5 egocentric window | **0.994 success, 0.037 violations/ep** (23× fewer). Frame stacking adds +0.004 | memory; isolates the window itself |

So the limit is the **observation encoding**. The full-grid encoding places forbidden
regions — which are *resampled every episode* — at absolute coordinates, forcing the
policy to learn a position-dependent map. An egocentric crop makes "forbidden cell to
my left" a single pattern that means the same thing everywhere on the grid.

Nothing about the constraints, the algorithm, or the compute budget needs to change to
act on this.

---

## The boundary

`ppo/core.py`, `ppo/buffer.py`, `ppo/train.py` are **frozen and byte-identical**. All
three changes below are `GridNavConfig` fields plus one script fix. The nested `env:`
block already flows through `ppo/config.py::_merge`, and `ActorCritic` already takes
`obs_dim` as a constructor argument, so a new observation shape needs no code change.

No Lagrangian, no cost critic, no CNN, no recurrence, no action masking.

---

## Change 1 — fix the optimality oracle *(measurement bug, no retraining)*

`scripts/eval.py:219` computes the oracle from `info["manhattan"]`:

```python
d0 = info.get("manhattan")
optimal.append(cfg.goal_reward + cfg.step_penalty * d0)
```

Manhattan distance **ignores walls and forbidden regions**, so on every constrained
config the oracle assumes a straight path through cells the agent may not enter. The
oracle return is too high, and every `optimality` figure in `RESULTS_CONSTRAINTS.md`
(−0.962 for `static`, −1.127 for `static_big`) is inflated in magnitude by an unknown
amount. The success and cost columns are unaffected.

**Edit:**

* `envs/grid_nav.py:242` — generalise the existing BFS `_goal_reachable(blocked)` into
  `_bfs_dist(blocked) -> int | None` returning the distance. `_goal_reachable` becomes
  `_bfs_dist(...) is not None`, so `_reset_constraints`'s reachability resampler is
  unchanged.
* `_get_info` — emit `info["shortest_path"]`, computed over
  `walls | constraints.permanent_blockers()`.
* `scripts/eval.py` — prefer `info["shortest_path"]`, fall back to `info["manhattan"]`
  so old checkpoints still evaluate.

**Size:** ~30 lines. **Cost:** no training. Re-run `eval_sweep.py` over the 19 existing
runs and regenerate the table.

**Test:** on `gridnav_c_none` (no walls, no constraints) BFS distance must equal
Manhattan distance *exactly* at every reset. That single assertion pins the refactor.

---

## Change 2 — egocentric + goal-relative observation *(the headline)*

Port the windowed observation from `feat/gridnav-partial-obs`, where it is already
implemented and covered by 256 passing tests, and add the one field it lacks.

**Edit:**

* Merge `obs_window`, `obs_oob_plane`, `_crop`, `_obs_side` from wt4's
  `envs/grid_nav.py`. This is a port, not new code.
* **New field** `obs_goal_vector: bool = False` — append `(Δrow, Δcol)` normalised to
  `[−1, 1]` to the flattened observation. Without it, a goal outside the window is
  simply absent and the agent must search; with it the agent always knows the
  *direction* home while still seeing obstacles only locally. This is what makes the
  representation egocentric **and** goal-aware, and it is the only genuinely new piece.
* Side effect worth having: observation dimension becomes `C·w² + 2`, independent of
  `size`. That closes the cross-size transfer limitation recorded as open in
  `CLAUDE.md`.

**Configs:** the 8 static-family configs re-expressed at `obs_window: 5`,
`obs_goal_vector: true`, named `gridnav_ce_*.yaml` so the originals stay intact for the
comparison. 8 configs × 3 seeds × 1M steps ≈ **1.9 h** at 7-wide.

**Expected:** `static` 0.340 → ~0.99, already measured on wt4 at a different budget;
this confirms it at 1M/48. The genuinely open questions — and the reason to run the
whole family rather than one config — are whether it also lifts `static_big` (0.177),
`static_p5` (0.131) and `static_bt3` (0.384). Those are **not** predicted by the
existing result.

---

## Change 3 — turn on shaping, with a constraint-aware potential

Potential-based shaping is **already implemented and already correct**:
`envs/grid_nav.py:327-332` applies `γΦ(s′) − Φ(s)` with `Φ(terminal) := 0` enforced,
and `ppo/config.py` asserts `shaping_gamma == gamma`. But `_potential()` (line 400) is
`−manhattan(agent, goal)`, and **not one of the 20 constraint configs enables it**.
This is the largest built-but-unused lever in the repo.

Manhattan is the wrong potential here for the same reason it is the wrong oracle: it
tells the agent to walk straight at a forbidden region.

**Edit:**

* **New field** `shaping_potential: str = "manhattan" | "bfs"`, defaulting to
  `"manhattan"` so `configs/gridnav_shaped.yaml` keeps its current meaning.
* `_potential()` gains a `bfs` branch reusing Change 1's `_bfs_dist` over
  `walls | permanent_blockers()`. Cache per episode; for `static` the blocker mask
  never changes within an episode, so this is one BFS per reset, not per step.
* Enable it on the static family (a `shaping: true` line in the `gridnav_ce_*` configs,
  or a parallel `gridnav_cs_*` set if we want shaping isolated from the window).

**Expected:** the largest effect on `static_p5`. A −5.0 penalty makes standing still
locally optimal — the agent has learned to avoid the region by not moving. A dense
potential restores a gradient toward the goal *without weakening the penalty*, which is
the only change here with a chance of moving the penalty sweep's Pareto front rather
than sliding along it.

**Test — non-negotiable, and it must pass before any training run is launched.** On a
small enumerable grid, value-iterate the shaped and unshaped MDPs and assert the greedy
policies match at every state. Shaping that changes the optimal policy is a silent
correctness bug and is invisible in training curves.

---

## Change 4 — extend the potential to the temporal families

Changes 1–3 do nothing for `trigger_lockout` and `periodic`, which are the *worst*
performers in the sweep: `lock_ep` at 0.182 and `periodic_6_3` at 0.224, both below
their 0.285 random baseline. A static potential cannot help them, because their passable
set changes *within* an episode — a cell that is forbidden at t=10 may be free at t=15,
so a time-blind `Φ(s)` gives the wrong gradient half the time.

Devlin & Kudenko (2012) extend Ng's invariance result to a time-indexed potential:
`F = γΦ(s′,t′) − Φ(s,t)` is still policy-invariant. That is exactly the shape needed.

**Edit:**

* `_potential()` takes the current step, and the `bfs` branch computes its blocker mask
  from `constraints.active_mask()` at that step rather than `permanent_blockers()`.
* The existing `Φ(terminal) := 0` guard at `envs/grid_nav.py:327-332` is unchanged and
  still load-bearing.
* Caching is per `(step, blocker-mask)` rather than per episode — for `periodic` the
  mask cycles with period ≤ 6, so the cache stays small.

**Size:** one extra argument and one changed mask source, on top of change 3. It is a
small delta *because* change 3 built the BFS potential first — which is why they are
ordered this way.

**Expected:** this is the only change in this document aimed at `lock_ep` and
`periodic`. It is also the most uncertain: those families may be limited by the same
observation encoding that change 2 fixes for the static family, in which case change 2
lifts them and this adds little. Running change 2 on the temporal configs first would
tell us — worth doing, and cheap, since the configs already exist.

**Test:** the same policy-invariance check as change 3, but on a grid with a periodic
constraint, so the time-indexed potential is exercised rather than the static one.

---

## Change 5 — count-based exploration bonus *(the one change that touches `ppo/`)*

The remaining failure that neither representation nor shaping obviously explains is
`static_p5` at 0.131 with `penalty: -5.0`. The diagnosis from the sweep is that a −5.0
penalty makes standing still locally optimal — the agent avoids the region by not
moving. That is an *exploration* failure, and Go-Explore's "detachment" describes it
well.

`CountBonusWrapper` in `envs/wrappers.py`: `r += β/√N(s)`, `N` keyed on the agent cell,
β annealed linearly to 0 across training so the final objective is unbiased
(Bellemare et al. 2016; Tang et al. 2017 for the gridworld recipe).

**The trap, and it is one this repo has already paid for.** `CLAUDE.md` records that
per-sub-env wrappers with independent statistics cost Pendulum −920 against −213, and
that `share_obs_rms()` exists specifically to hand every sub-env one shared
`RunningMeanStd`. A count table has exactly the same shape — 8 sub-envs would keep 8
disagreeing tables, each seeing an eighth of the data. **Mirror `share_obs_rms()`**:
add `share_count_table()`, called from `make_vector_env`, asserting `SyncVectorEnv` for
the same reason the existing one does.

**This is the only change here that touches `ppo/`** — `ppo/utils.py::make_env` for the
wrapper, and `ppo/config.py` for the two new `Args` fields. Neither is the algorithm:
`core.py`, `buffer.py` and `train.py` stay byte-identical.

**Run it last**, and only after change 2 has been measured, so its contribution is
separable rather than being credited with the representation fix's gain.

---

## Cost summary

| change | new code | `ppo/` touched | compute |
|---|---|---|---|
| 1 · BFS oracle | ~30 lines + 1 test | no | none |
| 2 · egocentric + goal vector | port + 1 field | no | ≈ 1.9 h |
| 3 · BFS potential | 1 field + 1 branch | no | ≈ 1.9 h |
| 4 · time-indexed potential | 1 arg + 1 mask source | no | ≈ 1.2 h |
| 5 · count bonus | 1 wrapper + 1 share helper | `utils.py`, `config.py` | ≈ 1.9 h |

Run in order. Change 1 first because it fixes the metric everything else is judged by;
change 5 last because it is the only one whose gain could be confounded by the others.

---

## Reading list

**Shaping (change 3).**
Ng, Harada & Russell (1999), *Policy Invariance Under Reward Transformations*, ICML —
the theorem already cited at `envs/grid_nav.py:60`.
Wiewiora (2003), *Potential-Based Shaping and Q-Value Initialization are Equivalent*,
JAIR — why shaping helps: it is a value-function prior, so `explained_variance` is the
metric to watch.
Grześ & Kudenko (2008), *Plan-Based Reward Shaping for RL*, IEEE IS — using a planner's
distance-to-goal as the potential, i.e. exactly the BFS potential above.
Trott et al. (2019), *Keeping Your Distance*, NeurIPS — the failure mode to guard
against: distance shaping creating local optima at obstacles.
Devlin & Kudenko (2012), *Dynamic Potential-Based Reward Shaping*, AAMAS — the
invariance result for a time-indexed `Φ(s,t)`, which is what change 4 rests on.

**Exploration (change 5).**
Tang et al. (2017), *#Exploration: A Study of Count-Based Exploration for Deep RL*,
NeurIPS — the direct recipe; gridworlds are where this is strongest and cheapest.
Bellemare et al. (2016), *Unifying Count-Based Exploration and Intrinsic Motivation*,
NeurIPS — the theory behind `1/√N(s)`, and why the bonus must be annealed to keep the
final objective unbiased.
Ecoffet et al. (2021), *First Return, Then Explore* (Go-Explore), Nature — diagnostic
framing for `static_p5`, where the agent has learned to stand still.

**Representation (change 2).**
Chevalier-Boisvert et al. (2019), *BabyAI*, ICLR, and *Minigrid & Miniworld* (2023),
NeurIPS D&B — the standard gridworld benchmark uses an egocentric partial view by
default; our 0.397 → 0.994 result is a rediscovery of that design choice.
van der Pol et al. (2020), *MDP Homomorphic Networks*, NeurIPS — formalises the
symmetry an egocentric view exploits.

**Context for what we are not doing.**
Achiam et al. (2017), *Constrained Policy Optimization*, ICML, and Ray, Achiam & Amodei
(2019), *Benchmarking Safe Exploration in Deep RL* — the principled answer to our
penalty sweep, and the source of the cost-channel convention this repo already follows.

---

## Verification

```bash
make test                                                  # all 194 tests stay green
.venv/bin/python -m pytest tests/test_shaping.py -q        # the policy-invariance spec
.venv/bin/python -m ppo.train --config configs/debug.yaml  # seconds-long smoke run
```

**The golden invariant, at every change.** Every new field defaults to off, and with it
off the `(obs, reward, terminated, truncated, info)` stream — *including the
`np_random` draw order* — must hash identically to before. This is what keeps
`RESULTS.md` and `RESULTS_CONSTRAINTS.md` reproducible.

Then, per change:

```bash
.venv/bin/python scripts/sweep.py --configs 'configs/gridnav_ce_*.yaml' --seeds 1 2 3 --jobs 7
.venv/bin/python scripts/check_run.py --pattern 'runs/GridNav-v0__*ce_static__*' \
    --require charts/episodic_return --require charts/episodic_cost --all
.venv/bin/python scripts/eval_sweep.py --runs 'runs/GridNav-v0__ppo_ce_*' --episodes 500
.venv/bin/python scripts/eval.py --policy random --config-env configs/gridnav_ce_static.yaml \
    --episodes 2000 --out-json runs/random_gridnav_ce_static.json
```

Protocol, unchanged from Week 2 and for reasons this project measured the hard way:

* **3 seeds**, always; report the spread, not just the mean.
* **Both greedy and sampling** evaluation. Greedy livelocks on blocking constraints —
  it repeats one (state, action) pair ~40× in a 48-step episode — so sampling is the
  headline metric, and the gap between the two is itself diagnostic.
* **A config-matched random baseline**, freshly measured. `dgc_static_k2` scoring
  *exactly* its own random baseline (0.328) is why this is not optional.
* `make watch CKPT=...` on at least one checkpoint. Watching an agent get bounced and
  walk straight back in is worth more than any curve — it is how the trigger-plane bug
  was found.

---

## Not yet, and why

| idea | why deferred |
|---|---|
| Success-triggered curriculum (ADR-style) | Same shared-state trap as change 5, plus the curriculum state must be excluded from the golden-hash tests or `kind: none` reproducibility breaks. Attacks `static_p5` from a second direction, so it is only worth building if change 5 does not. |
| RND instead of tabular counts (Burda et al. 2019) | Only if change 5's counts saturate. An 8×8 grid has 64 cells, so they almost certainly will not. |
| D4 symmetry canonicalisation | Likely partly redundant with the egocentric view of change 2. Measure that first. The action relabelling also has to be exact, and needs a round-trip test. |
| Env-maintained memory plane | Targets the `w=3` regime where `ev_peak` is pinned at 0.398 — that belongs to the partial-obs branch, not the static family. |
| PPO-Lagrangian, CNN encoder, LSTM, action masking | Out of bounds — all modify the frozen algorithm or the policy head. The penalty sweep (−0.25 → −5.0 cuts violations 40% and success 87%) is the recorded argument for the first of these when that constraint is lifted. |
