# Week 3 — Demonstrations beat interaction, and PPO became the bottleneck

**PPO unchanged · 4 PointMaze maps · 4,600 demonstrations · 424 tests · CPU only**

The week's restriction was that **the PPO algorithm does not change**. The question
was whether better representation, initialisation and data could make it a robust
constrained navigator anyway.

The answer is more interesting than yes or no. Every data-side intervention
worked, several by large margins — and the binding constraint turned out to be
PPO itself. Doing what the brief asked (leave the algorithm alone, change the
data) is precisely what made that visible.

Four results are worth the reader's time:

1. **Behavioural cloning alone beats 1M steps of PPO by 2.4x** on both maps that
   have headroom — 0.400 → **0.969** on Medium, 0.381 → **0.929** on Large — with
   **zero environment interaction** and 3–6x lower seed variance.
2. **Running unchanged PPO on that BC policy makes it worse**, at every learning
   rate tested, on both maps. Not "fails to improve" — *degrades*, monotonically,
   from the first update. A critic explaining 92% of return variance does not
   prevent it.
3. **Demonstration diversity beats demonstration quantity, decisively.** A
   3-map mixture with **25–42% *less* data** generalises **+0.13 to +0.17** better
   to an unseen map than a single-map set. Tripling data from the *same* maps buys
   +0.02 to +0.06.
4. **Violating demonstrations help exactly when they supply state coverage the
   positive set lacks** — measured, not assumed, and it resolves the brief's own
   warning about negative data into a rule you can check before training.

**Documents**: [`GPU_BENCHMARK.md`](GPU_BENCHMARK.md) ·
[`PHASE0_BASELINE.md`](PHASE0_BASELINE.md) · [`PLANNER.md`](PLANNER.md) ·
[`PHASE1_DATASETS.md`](PHASE1_DATASETS.md) · [`PHASE2_BC.md`](PHASE2_BC.md) ·
[`PHASE3_BC_TO_PPO.md`](PHASE3_BC_TO_PPO.md) +
[`addendum`](PHASE3_LR_ADDENDUM.md) ·
[`PHASE4_CONSTRAINT_AWARE_BC.md`](PHASE4_CONSTRAINT_AWARE_BC.md) ·
[`GENERALIZATION.md`](GENERALIZATION.md) · [`MIXTURE_BC.md`](MIXTURE_BC.md)

**Figures**: `figures/bc_summary.png`, `figures/bc_trajectories.png`,
`figures/phase3_bc_to_ppo.png`

---

## 1. The PPO invariant, stated first because everything rests on it

```
ppo/config.py | 12 ++++++++++++    one field:  init_from
ppo/train.py  |  7 +++++++         two functional lines
ppo/utils.py  | 49 +++++++++++++++ one function: load_init_checkpoint
3 files changed, 68 insertions(+), 0 deletions(-)
```

**No existing line of PPO was modified or removed.** Loss, clipped surrogate, GAE,
advantages, returns, schedule, minibatching: untouched. `init_from` defaults to
`""`, so the default path is byte-identical to before the field existed.

`tests/test_ppo_init_from.py::test_ppo_diff_is_purely_additive` enforces this
mechanically — it parses `git diff` and fails on any removed line. That is the
section 35 guard, and it is a test rather than a promise.

## 2. Week 2 motivation, and what Phase 0 changed about it

Week 2 ended with three open items: seed-dependent optimisation basins, an
unexplained wall-hugging pathology attributed to penalty shape, and a suspicion
that UMaze was too easy to discriminate methods.

Phase 0 reproduced Week 2 exactly (381 tests; all-walls mean 0.855 against 0.855
reported) and then added three stock maps. Two findings reframed the week:

**UMaze and Open are saturated; Medium and Large are not.** 1M-step PPO reaches
0.400 and 0.381 there against random 0.140 and 0.106 — real headroom. Week 2's
suspicion is confirmed, and later measured in its strongest form: a UMaze-trained
BC policy scores **0.095 on Large, *below* the 0.106 random baseline**. A policy
can look perfect on UMaze and carry no navigational competence at all.

**Wall-hugging is not constraint-induced.** These runs have no constraint (every
cost exactly 0.000) and hug walls at 63–85%. The SB3 oracle, run to settle it,
does the same — and also fails these maps (0.433 / 0.282), which incidentally
**validates our PPO** (0.400 / 0.381) as matching a known-good implementation.
Week 2 attributed 90.9% hugging to penalty magnitude and shape; that attribution
is at minimum incomplete.

## 3. Method

**The demonstrator** (`envs/planner.py`). The SB3 oracle was rejected as a
demonstration source *because it was measured* — at 0.433/0.282 most of its
trajectories are failures. Instead, a geometric planner: Dijkstra on an
occupancy grid, computed once per (goal, geometry) as a **cost-to-go field**
(mirroring `grid_nav.py::_dist_field`), with **clearance in the edge cost** rather
than only in the feasibility test, tracked by pure-pursuit + velocity PD.

It solves **all four maps at 1.000**, at 50.7 steps on UMaze against trained PPO's
49.6 while carrying more clearance (0.392 vs 0.317). Constraint-aware by
construction: on the Week 2 wedge it scores 1.000 success at **0.000 cost**,
against the constraint-blind variant's 8.150.

**The data** (`bc/dataset.py`, `scripts/gen_demos.py`). 4,600 episodes / 380,196
transitions across four modes — `expert`, `blind` (routes as if regions were not
there), `detour` (routed *via* a forbidden region, then recovers), `mixed`.
Labels describe what happened, not what was requested. No-leakage is a **checked
property**: `test_stored_observations_match_a_live_env` replays an episode against
a fresh env and requires every stored observation to match to 1e-6.

**BC** (`bc/train.py`) trains **unmodified `ppo.core.ActorCritic`** and writes via
**`ppo.utils.save_checkpoint`**, so the checkpoint is indistinguishable from a PPO
one and the handoff is a `state_dict` load. Splits are by **episode**, never
transition. Observation statistics come from the **training split only** and are
pinned byte-for-byte against the evaluator's transform.

## 4. Results

### 4.1 The experiment table (section 36)

Success rate, 500 episodes, greedy, 3 seeds. Constrained columns are UMaze.

| method | Medium | Large | wedge (cost) | all-walls (cost) | seed std (Large) |
|---|---|---|---|---|---|
| random policy | 0.140 | 0.106 | — | — | — |
| **PPO** (1M steps) | 0.400 | 0.381 | 0.245 (0.90) | 0.855 (5.02) | 0.176 |
| SB3 oracle (1M steps) | 0.433 | 0.282 | — | — | 0.013 |
| **BC** | **0.969** | **0.929** | 0.977 (4.91) | 0.965 (15.57) | 0.031 |
| BC → PPO (lr 3e-4) | 0.851 | 0.454 | — | — | 0.068 |
| BC+value → PPO (lr 3e-4) | 0.905 | 0.557 | — | — | 0.161 |
| **BC → PPO (lr 3e-5)** | 0.865 | **0.766** | — | — | 0.093 |
| BC → PPO (lr 1e-5) | 0.831 | 0.762 | — | — | 0.153 |
| BC + aux safety head | — | — | 0.979 (7.30) | **0.981 (13.41)** | — |
| BC naive on all data | — | — | 0.974 (13.47) | 0.975 (**7.90**) | — |
| *geometric planner* | *1.000* | *1.000* | *1.000 (0.88)* | *1.000 (0.63)* | *0.000* |

### 4.2 Generalisation to an unseen map (sections 19–20, Q10)

200 episodes on a map never seen in training. **Matched** mixtures use *fewer*
transitions than the single-map baseline they beat.

| held-out | single (best) | MIX matched | MIX full (3x) | in-dist | random |
|---|---|---|---|---|---|
| **Large** | 0.438 *(Medium)* | **0.568** | **0.628** | 0.929 | 0.106 |
| **Medium** | 0.632 *(Large)* | **0.797** | **0.813** | 0.969 | 0.140 |

| change | Δ success | Δ data |
|---|---|---|
| single → MIX matched (hold Large) | **+0.130** | **−25%** |
| single → MIX matched (hold Medium) | **+0.165** | **−42%** |
| MIX matched → MIX full | +0.060 / +0.016 | +200% |

### 4.3 Seed analysis (section 21)

| arm | Medium std | Large std |
|---|---|---|
| PPO random init | 0.094 | 0.176 |
| **BC** | **0.013** | **0.031** |
| BC → PPO (best lr) | 0.016 | 0.093 |

BC reduces seed variance **7x on Medium and 5.7x on Large** (Q3: yes). Every BC
seed on every map lands within 0.031 of its siblings, against PPO's Large seeds
spanning 0.254–0.630. The variance returns as soon as PPO runs.

## 5. Failure analysis (section 31)

| category | observed where | evidence |
|---|---|---|
| **B. wall hugging** | PPO and SB3 on unsolved maps; BC under transfer | 63–85% of steps; median clearance 0.103 |
| **G. inefficient but safe** | BC on Large | 193–234 steps vs planner's 131 |
| **I. failure to generalise** | BC across geometries | 0.929 in-dist → 0.163 (UMaze-trained) on Large |
| **J. seed-dependent basin** | PPO everywhere, incl. the SB3 oracle | oracle Medium: 0.314/0.676/0.308 |
| **A. constraint violation** | BC on all-walls | 15.57 cost vs expert's 0.628 |

### The 0.103 signature

Median wall clearance of **0.103** — contact, against a ~0.10 ball radius — appeared
in **five independent contexts**: PPO on unsolved maps, the SB3 oracle on unsolved
maps, PPO after degrading a BC policy, BC evaluated outside its training geometry,
and single-map BC under transfer. It never appears in a policy that is succeeding,
and it recedes monotonically as competence rises (0.103 → 0.150 → 0.171 → 0.200
across the mixture arms).

**The geometry does not force it**: the planner holds 0.38 on the same maps.

*Interpretation, consistent across all five but not causally established:* 0.103 is
the signature of a policy operating **outside its competence**, whatever produced
that incompetence. It is not specific to constraints (Week 2's reading), not
specific to PPO, and not specific to failure-to-train.

## 6. What worked

* **BC initialisation improves PPO enormously** (Q1: yes) — 0.400 → 0.865,
  0.381 → 0.766. Just not as much as not running PPO.
* **Demonstration diversity** (section 16 answered) — the single largest
  generalisation lever found, and it costs *less* data.
* **A geometric planner as demonstrator.** 1.000 on every map, constraint-aware by
  construction, works on unseen geometry. It also settled Phase 0's open question
  by existence: contact is not forced by the maze.
* **Clearance in the planner's objective.** BC inherits it (0.354 vs PPO's 0.104),
  and it survives until PPO runs.

## 7. What failed, and why

**PPO fine-tuning of a good policy.** Every BC-initialised run starts at 0.92–0.99
and ends lower, at every learning rate. Lowering the rate 10x recovers most of the
loss on Large (0.454 → 0.766) and **none** on Medium (0.851 → 0.865). *Hypothesis:*
under sparse reward the only signal comes from successful episodes, the inherited
Gaussian std (~0.33) injects noise into every action, and on long horizons that
noise makes most rollouts fail, so advantages reflect which noise happened to
succeed rather than anything about the policy. **Supporting evidence:** Large
yields 2,024–2,780 episodes per 1M steps against Medium's 5,551–7,709. **Not
tested:** the std probe itself, which is now the leading explanation for Medium.

**The auxiliary constraint-risk head.** It learned the task nearly perfectly —
held-out **AUC 0.983** — and barely changed behaviour (15.6 → 13.4 on all-walls,
*worse* on the wedge). *Interpretation:* the head shapes the trunk, but nothing in
the imitation loss asks the policy to *use* that estimate to avoid anything.

**BC's constraint satisfaction.** 15.57 cost on all-walls against the expert's
0.628 — 25x — while cloning that expert. The cause was then measured: **Dataset A
contains literally zero near-wall states** on all-walls, because a zero-cost
trajectory never goes near a wall. The policy has never seen the situation it
fails in. Adding violating data halves the cost there (7.90) and *triples* it on
the wedge (4.91 → 13.47), where coverage was already adequate.

## 8. Ablations

| ablation | result |
|---|---|
| value pretraining | EV 0.68 → 0.92; helps (+0.10 Large), does not prevent degradation |
| learning rate 3e-4 → 3e-5 → 1e-5 | Large 0.454 → 0.766 → 0.762; Medium flat |
| action noise σ 0.35 → 1.5 for data diversity | **null** — violation rate 1.4% → 1.3%, only length grew |
| obs-statistics refit on target map | **worse** in all 4 pairs (0.660 → 0.400) — normaliser is not the confound |
| mixture size-matched vs full | matched captures most of the gain (+0.130 of +0.190) |

## 9. Limitations

* **One environment family.** All four maps are stock axis-aligned corridor mazes
  on a unit grid. Section 18's L/S/bottleneck/multiple-route families and random
  connected maps are **not** built. The planner supports them unmodified.
* **Static constraints only.** Temporal, dynamic, conditional and combined
  constraints (sections 17, 20) are untouched in continuous control. The week's
  headline results are on *unconstrained* navigation, while the project's
  objective is constrained.
* **The architecture experiments (section 12) were not run.** `GPU_BENCHMARK.md`
  measured why: a plausible CNN encoder is **33–112x** the MLP's cost, roughly
  1.2–3.4 hours per 1M steps, and this machine's K80s cannot run CUDA at all.
* **3 seeds**, and the transfer matrix is 1 seed per cell.
* **Phase 3 conclusions are hyperparameter-bounded.** Three learning rates.
* **No DAgger** (section 15) and **no hard-negative mining** (section 14).

## 10. Recommended Week 4 direction

**1. Stop fine-tuning with vanilla PPO; anchor it.** The measured failure is that
PPO walks away from a good policy. The standard remedy is a KL penalty to the BC
policy — deliberately not implemented, because it adds a term to the PPO objective
and section 2 forbids it. **Week 4 should lift that restriction for this one
purpose**, since Week 3's evidence is that the restriction is now what binds.

**2. Run the std probe first** — it is config-only, costs one sweep, and is the
leading explanation for the residual Medium gap that step size does not explain.

**3. Build section 18's environment families.** Single-map training does not
produce a general navigator, and mixture training is the strongest lever found.
This is a *data* change: the planner already works on any geometry.

**4. Move the constraint work to continuous temporal/dynamic families.** The
static-constraint story is now well characterised; the project's actual objective
is not.

**5. Treat coverage as a first-class dataset statistic.** "Violating data helps iff
it supplies missing state coverage" is checkable before training and predicted
both Phase 4 outcomes.

---

## 11. Answers to section 32

| Q | answer |
|---|---|
| Q1 BC improves PPO convergence? | **Yes**, large (0.400 → 0.865; 0.381 → 0.766) |
| Q2 BC improves final success? | **vs PPO yes; vs BC-alone no** — every PPO arm is worse |
| Q3 BC reduces seed variance? | **Yes**, 7x Medium / 5.7x Large |
| Q4 violating examples improve avoidance? | **Config-dependent** — determined by state coverage |
| Q5 negative data teaches bad behaviour? | **Yes on the wedge** (cost 3x); not universal |
| Q6 hard-negative mining? | **Not run** |
| Q7 DAgger? | **Not run** |
| Q8 CNN generalises better? | **Not run** — cost measured at 33–112x (`GPU_BENCHMARK.md`) |
| Q9 explicit constraint encoding? | **Partially** — aux head reached AUC 0.983 and changed little |
| Q10 generalises to unseen geometry? | **Poorly alone; substantially better with mixture** (0.438 → 0.628) |
| Q11 unseen constraint configurations? | **Not run** |
| Q12 combinations of constraints? | **Not run** |
| Q13 reduces seed basins? | **Yes for BC**; basins return once PPO runs |
| Q14 is UMaze too easy? | **Yes, decisively** — UMaze-trained BC is *below random* on Large |
| Q15 CPU- or GPU-bound? | **Neither — dispatch-bound.** 1.2 MFLOP/forward; batch 8→2048 is 256x work for 5.1x time |
| Q16 newer GPU worth it? | **No for the MLP; yes specifically for the section 12 CNN** |

---

## 12. Mistakes worth recording

* **I overstated Phase 3.** "On Large PPO costs 40% of the BC policy" was measured
  at one learning rate. At a fine-tuning-appropriate rate it costs 18%. Corrected
  in place in `PHASE3_BC_TO_PPO.md`, not only in an addendum.
* **I predicted the SB3 oracle would settle the wall-hugging question. It did not** —
  the oracle hugs walls *and* fails the maps, so it could not be the successful
  policy the comparison needed. The planner settled it later, by existing.
* **A silent observation-layout bug cost a 10-minute timeout.** `adapt_observations`
  flattens a Dict in **sorted key order**, so the layout is
  `[achieved_goal, desired_goal, observation]` — not the intuitive
  `[x, y, vx, vy, gx, gy]`. The controller read its own position as the goal,
  concluded it had arrived, and commanded nothing. No exception. Now pinned by a
  named test.
* **Forbidden regions were excluded from feasibility but not from the planner's
  cost**, so paths ran flush along a boundary: every waypoint legal (0 of 1420
  inside), 6.5 cost per episode once tracked. Fixed to 0.000.
* **Week 2's constraint validation has a latent gap.** It checks reset/goal *cell
  centres*, but PointMaze jitters both by up to 0.25 — so **16.2% of wedge resets
  begin inside a forbidden region and 12.2% of goals lie inside one**. Week 2's
  wedge cost figures carry an unavoidable floor. `all-walls` is clean (0.0%), so
  Week 2's headline positive result is unaffected. `envs/continuous_constraints.py`
  was deliberately **not** changed — that would alter the measured transition
  stream and break Week 2 reproducibility.
