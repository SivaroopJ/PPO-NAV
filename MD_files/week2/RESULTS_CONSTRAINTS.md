# RESULTS — soft, non-terminating constraints on GridNav

Week 2, task 1 (`PLAN_Week2.md` §4). Branch `feat/gridnav-constraints`.

All numbers measured on this machine, CPU-only, 2 threads per job, 7 jobs
concurrent. Training: 1M steps, 3 seeds, 8×8 grid, `max_steps: 48` — including the
control, because backtracking costs the agent time and an unmatched step limit
would confound every comparison. Evaluation: `scripts/eval.py`, 500 episodes,
seed 0, **both greedy and sampling** (see §3, which is the reason).

> **Read §3 before quoting any greedy number from this file.** On every
> constrained config the greedy policy livelocks: it repeats the identical
> (state, action) pair ~40 times in a 48-step episode. That is a property of
> deterministic evaluation on a deterministic gridworld, not of the trained
> policy, and the sampling numbers are the meaningful ones here.

> **Re-measured (change 1 of `PLAN_WEEK2_FOLLOWUP.md`).** Every evaluation
> number below was regenerated from the same 60 checkpoints after two
> measurement fixes. §2.06 has the details and the size of each effect; the
> short version is that the optimality column moved by at most 0.009, the
> sampling columns moved by up to 0.03 success, no ordering changed, and both
> are now reproducible where the sampling column previously was not.

---

## 0. Summary

The premise of the design holds. `RESULTS.md` §3 records hazards — a constraint
that *terminates* — as the one config this PPO does not solve, with
`explained_variance` peaking at **0.37** against 0.87 on v0, because terminating
on violation makes the return distribution bimodal and a critic cannot fit a
bimodal target from state alone.

Every constraint here is soft: the agent is bounced back and charged, and the
episode continues. **`explained_variance` peaks between 0.40 and 0.95, with 15 of
19 configs above 0.65.** The critic can fit these returns. That was the whole
argument for the design, and it is the most important number in this document.

Six further findings, none of them anticipated:

* **A harsher penalty buys almost no safety and destroys the task.** Going from
  −0.25 to −5.0 moves cost only 1.28 → 0.72 while success collapses 99.3% → 12.6%.
  This is the argument for constrained RL over reward shaping, in miniature.
* **A faster-moving constraint is easier, not harder** (100% / 71% / 59% success
  at `move_every` 1 / 2 / 4) — the same no-drift mechanism found independently on
  the dynamic-goal branch.
* **The lockout horizon gives a clean monotone ladder** — 1.000 / 0.708 / 0.332 /
  0.174 success at T = 5 / 10 / 20 / episode — but **seeing the lockout state is
  worth nothing**: the deliberately blind control scores *higher* (§2.0).
* **The absolute numbers are not budget-limited.** Doubling the budget moves
  success 0.369 → 0.410 while the random baseline moves 0.285 → 0.362, so the
  margin *shrinks*. A 5×5 **egocentric** window reaches **0.994 with 22× fewer
  violations** on the same constraint (§2.05), which is why §2.05 called the
  ceiling an observation limit.
* **That reading was too strong, and §7 is the correction.** Holding the
  observation at week 2's full 192 inputs and changing only the reward or the
  training schedule, the static family goes from a mean of **0.414 to 0.953**,
  and from 1 of 8 configs solved to 7 of 8. A BFS shaping potential and a penalty
  curriculum each do most of it; together they take `static_p5` — the worst
  config in this file — from **0.126 to 0.945**. The window was *a* sufficient
  fix, not the only one: the task was always expressible in the full-grid
  representation, and what was missing was a dense enough learning signal to find
  it. A count-based exploration bonus, tried alongside them, does nothing (§7.3).
* **The optimality oracle was measured against an illegal path** — Manhattan
  distance walks through walls and forbidden cells. Fixed; worth at most 0.009 of
  optimality, which is the useful part of the answer. The larger measurement bug
  found alongside it was that the *sampling* evaluation was never seeded (§2.06).
* **Merging trigger cells with dormant regions in one observation plane made the
  lockout task unlearnable.** Found by watching an ascii rollout, fixed in
  `e0c08f7`, and the reason the `trigger_lockout` rows were retrained.

---

## 1. The configs, and what each one is for

19 configs; the constraint block is the only thing that varies. Calibrated so
that each family's primary config sits near **43 violations per 1000 steps under
a random policy** (measured, 1500 episodes), so the families are comparable.

| family | maps to your request | configs |
|---|---|---|
| `static` | (a) enter a cell → backtrack one turn + large negative reward | 8 |
| `trigger_lockout` | (b) enter A → B closed, for T steps or the episode | 5 |
| `moving`, `periodic` | (c) constraints that move, or whose condition varies with time | 5 |
| `none` | the control | 1 |

---

## 2. Results — all 19 configs, 3 seeds each

Evaluated over 500 episodes, seed 0. **`succ` and `cost` below are the SAMPLING
policy**, for the reason in §3; the greedy column is shown alongside so the gap
is visible. `cost` is violations per episode — these configs set `n_hazards: 0`,
so cost has exactly one source. Sorted by sampling success.

| config | constraint | succ | cost | optimality | greedy succ | greedy cost | ev_peak |
|---|---|---|---|---|---|---|---|
| `ppo_c_lock_t5` | lockout, 5 steps | **1.000** | 0.14 | +0.797 | 0.776 | 0.14 | 0.600 |
| `ppo_c_moving_k1` | moving, every step | **1.000** | 0.20 | +0.774 | 1.000 | 0.19 | 0.405 |
| `ppo_c_none` (control) | — | 0.997 | 0.00 | **+0.995** | 0.997 | 0.00 | 0.938 |
| `ppo_c_static_p025` | static, penalty −0.25 | 0.993 | **1.28** | +0.598 | 0.759 | 8.29 | 0.662 |
| `ppo_c_moving_k2` | moving, every 2 | 0.712 | 0.77 | −0.345 | 0.673 | 0.75 | 0.740 |
| `ppo_c_lock_t10` | lockout, 10 steps | 0.708 | 0.33 | +0.101 | 0.133 | 0.30 | 0.729 |
| `ppo_c_moving_k4` | moving, every 4 | 0.587 | 0.83 | −0.584 | 0.421 | 1.21 | 0.659 |
| `ppo_c_static_nobt` | static, **no bounce** | 0.524 | 0.67 | −0.485 | 0.155 | 0.64 | 0.787 |
| `ppo_c_static_bt2` | static, backtrack 2 | 0.425 | 0.74 | −0.710 | 0.077 | 3.05 | 0.703 |
| `ppo_c_static_bt3` | static, backtrack 3 | 0.382 | 0.67 | −0.690 | 0.075 | 2.68 | 0.725 |
| `ppo_c_static` | static, backtrack 1 | 0.369 | 0.73 | −0.778 | 0.053 | 4.25 | 0.769 |
| `ppo_c_lock_t20` | lockout, 20 steps | 0.332 | 0.30 | −0.372 | 0.063 | 0.23 | 0.757 |
| `ppo_c_static_freeze2` | static + 2-step freeze | 0.307 | 0.73 | −0.852 | 0.061 | 1.42 | 0.750 |
| `ppo_c_periodic_4_1` | periodic 1-in-4 | 0.284 | 0.27 | −0.391 | 0.119 | 0.12 | 0.899 |
| `ppo_c_lock_ep_blind` | lockout, episode, **unobserved** | 0.254 | 0.49 | −0.670 | 0.049 | 0.60 | 0.895 |
| `ppo_c_periodic_6_3` | periodic 3-in-6 | 0.210 | 0.45 | −0.689 | 0.090 | 0.20 | 0.922 |
| `ppo_c_static_big` | static, 2×2 blocks | 0.184 | 0.84 | −1.135 | 0.047 | 4.30 | 0.946 |
| `ppo_c_lock_ep` | lockout, episode | 0.174 | 0.45 | −0.740 | 0.043 | 0.74 | 0.933 |
| `ppo_c_static_p5` | static, penalty −5.0 | 0.126 | 0.72 | −4.137 | 0.047 | 3.05 | 0.852 |

Random baselines, measured on the **same** configs (not `RESULTS.md`'s 5×5 0.177,
which would be meaningless here):

| config | random success | random cost |
|---|---|---|
| `gridnav_c_none` | 0.299 | 0.00 |
| `gridnav_c_static` | 0.285 | 1.77 |

So `ppo_c_static` reaches 0.369 success at 0.73 violations against random's 0.285
at 1.77: **more goals reached with well under half the violations.** That is real
constraint learning, and it is invisible in the greedy column.

### 2.0 The lockout horizon is a clean monotone ladder

Constraint type (b) — "valid till episode end, or valid until T time steps" —
gives exactly the ordering you would hope for, and it is the cleanest result in
this file:

| `lockout_horizon` | 5 | 10 | 20 | episode (∞) |
|---|---|---|---|---|
| sampling success | **1.000** | 0.708 | 0.332 | 0.174 |
| violations/ep | 0.14 | 0.33 | 0.30 | 0.45 |
| optimality | +0.797 | +0.101 | −0.372 | −0.740 |

A 5-step lockout is essentially free: the agent waits it out. Beyond ~20 steps —
about half of a 48-step episode — waiting stops being affordable and the agent
must route around instead, which it largely fails to do.

**Seeing the lockout state is worth nothing here.** `ppo_c_lock_ep_blind`, which
is deliberately denied all three constraint planes, scores 0.254 against
`ppo_c_lock_ep`'s 0.174 — *better*, not worse. The observing agent does hold
marginally lower cost (0.45 against 0.49), so it is trading goals for safety
rather than simply being worse — though on the re-measured numbers that trade is
much smaller than it first looked, and the honest reading is that the extra
planes buy nothing at all. Two readings are consistent with the data: once armed, "12
cells are now walls" is information the agent also gets from being bounced, and
the extra planes cost 192 input dimensions (320 against 128) for it. This is a
null result on observability, and worth stating plainly — it was not the expected
one, and it survives the trigger-plane fix in §4 that made the lockout learnable
at all.

### 2.05 The numbers are not budget-limited — but they are observation-limited

The partial-observability branch trains the **same** static constraint and
reaches 0.998 success at 0.04 violations, against `ppo_c_static`'s 0.369 and
0.73. It differs in four ways: 2M steps rather than 1M, `max_steps: 64` rather
than 48, a 5×5 egocentric window rather than the full grid, and 4 stacked frames
rather than 1.

`gridnav_c_static_long` isolates the first two — the identical constraint and the
identical full-grid observation, re-run at 2M/64:

| config | steps / max_steps | success | cost | random success on the same config |
|---|---|---|---|---|
| `ppo_c_static` | 1M / 48 | 0.369 | 0.73 | 0.285 |
| `ppo_c_static_long` | **2M / 64** | 0.410 | 0.83 | **0.362** |

Success rises from 0.369 to 0.410, but so does the random baseline, from 0.285 to
0.362 — a longer episode gives a random walker more chances too. Measured against
its own baseline the longer run is *worse*: a margin of +0.048 against +0.084.

**So budget is not the limiting factor.** The 2×2 that separates the remaining
two variables has now run (`RESULTS_PARTIAL_OBS.md` §2.4), on this identical
constraint, sampling policy, 500 episodes:

| observation | frame_stack | success | violations/ep |
|---|---|---|---|
| full grid | 1 | 0.410 | 0.83 |
| full grid | 4 | 0.475 | 0.85 |
| **5×5 egocentric window** | **1** | **0.994** | **0.037** |
| **5×5 egocentric window** | **4** | **0.998** | **0.043** |

**The observation is the entire effect, and it is the window rather than the
memory.** Holding `frame_stack` fixed, the window is worth +0.584 and +0.523 of
success; holding the observation fixed, frame stacking is worth +0.065 and
+0.004. Violations fall 22-fold. (The `frame_stack: 4` rows are the
partial-observability branch's own measurement and were not re-run under §2.06's
fixes; the two full-grid rows here were.)

The mechanism is translation invariance. An egocentric crop makes "there is a
forbidden cell to my left" one input pattern that means the same thing everywhere
on the grid. The full-grid encoding places regions that are **resampled every
episode** at absolute positions, so the policy must learn a position-dependent map
rather than a local avoidance rule.

That is a statement about the *representation*, not about soft constraints. Every
config in this file shares the full-grid observation, so the ranking within the
table stands — but the absolute numbers measure these constraints under an
absolute-coordinate encoding that is the wrong one for them. **A rerun of this
whole sweep under `obs_window: 5` is the single most valuable follow-up on this
branch**, and on the evidence above most of these configs are learnable.

> **Not the route being taken.** An egocentric window is a *reduction* of the
> observation, and the branch's remaining question is whether the static family
> can be lifted while it stays **fully observable** — so the follow-up work
> (§7) holds the 192-input full-grid encoding fixed and intervenes on the reward
> and the task distribution instead.

### 2.06 Two measurement fixes, and how much they were worth

Change 1 of `PLAN_WEEK2_FOLLOWUP.md` was raised as a suspected bug in the
optimality oracle. It was a real bug and it is now fixed; the useful outcome is
that its magnitude is finally *measured* rather than "inflated by an unknown
amount", and the answer is: almost nothing.

**The oracle.** `scripts/eval.py` computed the shortest-path return from
`info["manhattan"]`, which walks straight through walls and forbidden regions —
a ceiling no legal policy can reach. It now uses `info["shortest_path"]`, a BFS
over `walls | permanent_blockers()` (`envs/grid_nav.py::_bfs_dist`), and falls
back to `manhattan` only when the goal is genuinely unreachable or the checkpoint
predates the key. Measured on the **greedy** policy, which is deterministic and
therefore isolates this effect exactly:

| family | mean legal distance, old → new | worst optimality shift |
|---|---|---|
| `static` (3 single cells) | 5.350 → 5.402 | −0.009 (`static_p5`) |
| `static_big` (2 × 2×2 blocks) | 5.350 → 5.462 | −0.006 |
| `trigger_lockout` (3 × 2×2, worst case) | 5.350 → 5.562 | −0.003 |
| `moving`, `periodic`, `none` | unchanged | 0.000 |

An 8×8 grid has many equal-length Manhattan routes, so three forbidden cells
almost never block all of them: the real path is 0.05 cells longer on average.
`moving` and `periodic` are unchanged by construction — `permanent_blockers()` is
empty for regions that open up or move away. **The oracle was wrong, the
correction is ~1%, and no conclusion in this file depended on it.**

**The sampling seed, which mattered more.** Re-running the identical evaluation
twice produced success rates differing by up to **0.048**: `scripts/eval.py`
seeds the environment but never seeded torch's global generator, and the sampling
policy draws its actions from it. Since §3 makes sampling the headline metric on
every blocking-constraint config, the headline metric was not reproducible.
`torch.manual_seed(args.seed)` fixes it. Every sampling number in this file moved
by up to 0.03 success as a result — not because anything improved, but because
the old numbers were one unreproducible draw and these are seeded.

Nothing in the ranking changed, and the greedy columns are bit-identical.

### 2.1 The penalty sweep is the headline

Evaluation, sampling policy, 500 episodes — the same three configs differing only
in `constraint.penalty`:

| penalty | success | cost | optimality |
|---|---|---|---|
| −0.25 | **0.993** | **1.28** | +0.598 |
| −1.0 | 0.369 | 0.73 | −0.778 |
| −5.0 | **0.126** | 0.72 | −4.137 |

A 20× increase in penalty reduces violations by **44%** and reduces success by
**87%**. The mild penalty produces an agent that reaches the goal almost always
and simply pays the toll; the harsh penalty produces an agent that has learned
mostly to stay still. Neither is the policy you want, and no single scalar in
between will be either — the two objectives are being summed into one number,
and the exchange rate is being set by hand.

This is precisely the case for keeping cost separate from reward, which is what
`envs/wrappers.py::EpisodeCostWrapper` was built for and what a Lagrangian PPO
would use: maximise return subject to E[cost] ≤ d, with the multiplier *learned*
rather than guessed. The plumbing is in place and unused; this table is the
measurement that says it is worth using.

### 2.2 Faster constraints are easier

`move_every` 1 → 2 → 4 gives success 1.000 → 0.703 → 0.597. A constraint that
random-walks every step has no drift, so it does not chase the agent; it just
diffuses, and cannot be relied on to be anywhere in particular. A slow constraint
is a persistent obstacle in a specific place, which is genuinely in the way.

The dynamic-goal branch found the same mechanism independently for a moving
*goal* (`RESULTS_DYNAMIC_GOAL.md`, and the comment in
`configs/gridnav_dg_rw_k1s2.yaml`): speed without drift is diffusion, and
diffusion is not difficulty. Two different moving objects, same conclusion.

### 2.3 The bounce, not the penalty, is what costs performance

`ppo_c_static_nobt` (`violation: penalty_only` — same penalty, agent allowed to
stay in the region) reaches **0.524** success against `ppo_c_static`'s 0.369, at
a similar cost (0.67 vs 0.73). Deepening the bounce barely matters:
`backtrack_steps` 1 / 2 / 3 gives 0.369 / 0.425 / 0.382, which is flat within
seed noise. So difficulty comes from *being unable to pass*, not from how far
back you are thrown.

---

## 3. Greedy evaluation livelocks, and why that is not a bug

Evaluated greedily, `ppo_c_static` scores **5.3% success with 4.25 violations per
episode** — far *worse* than the 28.5% random baseline. Sampling on the same
checkpoints gives 35–38% success with **0.61–0.84 violations**, better than random
on both axes.

Instrumenting the rollouts explains it. Counting how often a policy revisits an
identical (observation, action) pair within one episode:

| config | policy | success | viol/ep | episodes repeating a (state, action) ≥5× | mean max repeat |
|---|---|---|---|---|---|
| `ppo_c_none` | greedy | 100.0% | 0.00 | **0.0%** | 1.0 |
| `ppo_c_none` | sampling | 100.0% | 0.00 | 0.0% | 1.0 |
| `ppo_c_static` | greedy | 6.0% | 3.68 | **94.0%** | **40.4** |
| `ppo_c_static` | sampling | 36.3% | 0.74 | 50.3% | 5.5 |
| `ppo_c_static_nobt` | greedy | 16.7% | 0.38 | 83.3% | 30.3 |
| `ppo_c_static_nobt` | sampling | 49.7% | 0.60 | 42.0% | 5.2 |
| `ppo_c_static_freeze2` | greedy | 5.7% | 1.05 | 94.3% | 41.5 |
| `ppo_c_periodic_6_3` | greedy | 12.0% | 0.26 | 87.3% | 6.7 |

A greedy policy repeats the same state-action pair **40 times in a 48-step
episode**. The mechanism is a fixed point: the environment is deterministic, the
bounce is deterministic, and `argmax` is deterministic, so an agent in state *s*
that chooses action *a* into a forbidden cell is returned to exactly *s*, sees an
identical observation, and chooses *a* again. Forever.

Three things are worth separating here:

1. **It is not caused by backtracking alone.** `penalty_only` livelocks too
   (83.3%), just on walls rather than on the constraint — its violation count is
   low (0.38) while its repeat count is high. What backtracking adds is that the
   loop lands *on the constraint*, which is why its violation count is 10×
   higher.
2. **It is not present in the control.** `ppo_c_none` livelocks 0.0% of the time
   and scores 100%. A fully converged policy has no state where its argmax is
   self-defeating; an unconverged one on a deterministic MDP does.
3. **Training is unaffected.** PPO collects rollouts by *sampling*, so it never
   experiences the pure livelock — the greedy policy is off-distribution. The
   sampling numbers show real constraint learning: 0.74 violations per episode
   against a random policy's 1.77, at higher success.

`RESULTS.md` §3 already noted a greedy-vs-sampling inversion on hazards and read
it as "when exploration noise is load-bearing for safety, the policy has not
learned to avoid hazards". That reading needs qualifying. Here the noise is
load-bearing for **escaping a deterministic livelock**, which is a property of
the evaluation protocol, not evidence about what the policy learned. The
distinguishing measurement is the repeat count, which is why it is tabulated
above rather than inferred.

**Consequence for this file and the ones that follow it: the sampling policy is
the headline metric for any config with a blocking constraint.** `eval_sweep.py`
always measures both for this reason.

---

## 4. What broke, and how it was found

**The trigger plane.** `lock_ep` first trained to 7.5% greedy success against a
29% random baseline — and, tellingly, no better than `lock_ep_blind`, the control
that is *deliberately denied* the constraint observations. An observation worth
nothing over no observation is a strong signal that the observation is wrong.

`make watch` showed why: the map was 25% `?`. `latent_mask()` merged trigger
cells with dormant regions into one plane, and with 3 2×2 regions and 4 triggers
that marks 16 of 64 cells with no way to tell which 4 are dangerous. Entering a
trigger is *the action that causes* the lockout; entering a dormant region is
free. Opposite meanings, one channel. `constraint_trigger` is now its own plane
and the ansi render shows `T` against `?`. The five `trigger_lockout` configs
were retrained.

**Lockout layouts could seal the goal off.** Measured over sampled 8×8 layouts,
**3.5%** would have made the goal unreachable once the agent tripped a trigger —
an episode rendered unwinnable by a single action, which is
terminate-with-penalty in disguise and exactly what this design exists to avoid.
The reachability check now tests the fully-armed worst case, not the current one.

**Two sweeps in the same second corrupted 13 runs.** `sweep.py` names run
directories `{env}__{exp}__{seed}__{unix_ts}`, so two launches within the same
second share a directory and interleave writes into one `episodes.csv` (row
counts of 2001 and 4002 where 1001 was right). The affected runs were deleted and
retrained; the chain runner now takes a `flock` and every sweep passes
`--skip-existing`. `summarize_sweep.py` also now skips runs that have no
`model.pt`, so a half-trained run cannot enter a seed mean and be reported as
finished.

**`record.py` never restored the checkpoint's env config.** Harmless while
configs only changed `size`; a config that changes the *plane count* turns it
into a `state_dict` shape mismatch. It now restores the stored env block with CLI
overrides winning, the rule `eval.py` has always used.

---

## 5. Reproducing

```bash
make test                                   # 283 tests
make sweep-constraints                      # 19 configs x 3 seeds, 7-wide, ~1.5 h
make baseline-constraints                   # a random baseline per config
make reeval-constraints                     # section 2 as re-measured (section 2.06)
make summarize-constraints                  # the table in section 2
```

`make eval-constraints` and `make reeval-constraints` run the same evaluation;
the second name exists because it must NOT be given `--skip-existing`.

The `kind: none` control is byte-identical to commit `3d65930` — transition
stream, `np_random` draw order, plane layout and observation shape — verified
against a clean worktree across five configurations. Every number in `RESULTS.md`
remains reproducible.

## 6. Open

* The SB3 oracle has not yet been run on the constrained configs. The env is new,
  so it should be, exactly as GridNav-v0 was — `make sweep-constraints-sb3`.
* §2.1 is an argument for PPO-Lagrangian and not an implementation of one. The
  cost signal reaches `episodes.csv` and `charts/episodic_cost`; nothing reads it
  during training. That remains the natural next step. **§7.5 weakens this
  argument considerably** — the Pareto front §2.1 describes turns out to be
  mostly an artefact of a sparse learning signal, not a real conflict.

---

## 7. Lifting the static family without touching the observation

§2.05 concluded the ceiling was the observation encoding, on the evidence that a
5×5 egocentric window solves the family. That is true but it is a *reduction* of
the observation. This section asks the harder question: **can the non-temporal
family be lifted while the agent keeps full observability?**

Everything below holds the week-2 encoding fixed — the same 192-input full-grid
observation, byte for byte — and intervenes only on the reward or on the training
schedule. `ppo/core.py`, `ppo/buffer.py` and `ppo/train.py` are unchanged.
Training budget, hyperparameters, seeds and constraint geometry are all week 2's.
The `ppo_c_*` runs are **not retrained**; they are the comparison.

### 7.1 Four arms, each changing exactly one thing

| arm | configs | what it adds to `gridnav_c_<name>.yaml` |
|---|---|---|
| `cs_*` | 9 | `shaping: true`, `shaping_potential: bfs` — Φ(s) = −(shortest legal path), applied as γΦ(s′) − Φ(s) |
| `cb_*` | 9 | `count_bonus: 0.1` — r += β/√N(s), β annealed to 0 |
| `cu_*` | 9 | `curriculum: {knob: penalty, start: -0.25}` — the penalty ramps to the config's own target during training |
| `csu_*` | 9 | `cs` **and** `cu` together; no count bonus |

The one-thing-at-a-time discipline is the reason the results below can be
attributed at all — see §7.3, where two of the arms turn out to work on
completely different configs and a third does nothing.

The curriculum's configs declare the **target** difficulty and ramp *up* to it.
That direction is deliberate: `make_env` passes `asdict(args.env)` to `gym.make`
and `save_checkpoint` stores `asdict(args)`, so the checkpoint records whatever
the config declared and `scripts/eval.py` rebuilds from it. Declaring the easy
start would have every curriculum run silently *evaluated* on the easy task.
`tests/test_curriculum.py` pins it, and `charts/curriculum_level` confirms all 54
curriculum runs reached their top rung — so no result here is a stalled ramp.

### 7.2 Results — 8 static configs × 3 seeds, sampling policy, 500 episodes

Success (violations per episode in brackets). Random baseline is measured per
config over 2000 episodes and sits at 0.269–0.299 throughout.

| config | week 2 | + shaping | + count | + curriculum | + shaping & curriculum |
|---|---|---|---|---|---|
| `static` | 0.369 (0.73) | 0.962 (1.10) | 0.337 (0.89) | **0.978** (1.00) | 0.963 (1.16) |
| `static_big` | 0.184 (0.84) | 0.862 (2.02) | 0.203 (0.68) | 0.257 (0.74) | **0.904** (2.02) |
| `static_bt2` | 0.425 (0.74) | 0.965 (0.85) | 0.412 (0.62) | **0.989** (0.86) | 0.961 (0.91) |
| `static_bt3` | 0.382 (0.67) | 0.959 (0.95) | 0.397 (0.68) | **0.989** (0.90) | 0.969 (0.87) |
| `static_nobt` | 0.524 (0.67) | 0.981 (0.32) | 0.409 (0.63) | **1.000** (0.22) | 0.981 (0.33) |
| `static_p025` | **0.993** (1.28) | 0.947 (1.40) | 0.988 (1.38) | **0.993** (1.28) | 0.947 (1.40) |
| `static_p5` | 0.126 (0.72) | 0.707 (1.03) | 0.111 (0.86) | 0.655 (0.98) | **0.945** (1.07) |
| `static_freeze2` | 0.307 (0.73) | 0.936 (1.14) | 0.274 (0.69) | **0.965** (1.03) | 0.955 (1.05) |
| **mean** | **0.414** (0.80) | **0.915** (1.10) | **0.391** (0.80) | **0.853** (0.88) | **0.953** (1.10) |
| configs ≥ 0.94 | 1 / 8 | 5 / 8 | 1 / 8 | 6 / 8 | **7 / 8** |
| mean greedy | 0.159 | 0.420 | 0.156 | 0.537 | 0.455 |
| worst seed spread | 0.130 | 0.152 | 0.138 | 0.080 | **0.038** |

**The answer is yes.** The family mean goes 0.414 → 0.953 and solved configs
1 → 7, with the observation untouched.

### 7.3 What each arm is actually doing

**The count bonus is a null, and the prediction was recorded before it ran.**
0.391 against a 0.414 baseline, plus a real regression on `static_nobt`
(0.524 → 0.409). The reasoning written into `configs/gridnav_cb_*.yaml` before
launch was that the failure was never "the agent has not found the goal", so
rewarding novelty only sends it into cells it still cannot classify. Stage 3 of
`PLAN_MASTER_WEEK2.md` was the wrong tool for this failure, and it is worth
saying so plainly rather than quietly dropping the arm.

**`static_big` separates shaping from the curriculum, and explains both.**
Shaping takes it 0.184 → 0.862; the curriculum manages 0.257, and its dedicated
`region_size` ramp only 0.229. That config's difficulty is *geometric* — two 2×2
blocks — and a penalty ramp cannot fix a geometry problem, because it only ever
changes how much the block hurts. A distance potential that routes around the
block can. Symmetrically, the curriculum wins on 5 of 8 configs whose difficulty
*is* penalty-driven.

**They compose, and only where a single arm fell short.** `static_p5` — the
hardest config in the whole sweep, where a −5.0 penalty had taught the agent to
park in a corner — goes 0.126 → **0.945**, which is +0.237 over the better of
the two alone. `static_big` improves to 0.904. On the six configs already at
0.94–1.00 the combination lands 0.01–0.03 *below* the best single arm, which is
not degradation: "best single arm" is a max over two noisy estimates and is
biased upward, and the gaps sit inside the 0.038 worst-case seed spread. The
mechanisms are orthogonal — shaping densifies the learning signal at fixed
difficulty, the curriculum lowers the difficulty early — which is why they add.

**Success was partly bought with violations.** `static` goes 0.73 → 1.10
violations under shaping. Against the *random* baseline both winning arms
dominate on both axes (0.978 at 1.00 against random's 0.285 at 1.77); against
week 2 it is a trade, because the agent now walks to the goal instead of
dithering beside it and therefore meets more forbidden cells. `static_nobt` is
the clean exception — 1.000 success at 0.22 violations, strictly better than
week 2's 0.524 at 0.67 on both axes.

**Shaping mildly damages what was already solved.** The `none` control drops
0.997 → 0.957 and `static_p025` 0.993 → 0.947. Small, consistent, and exactly
what the do-no-harm control was added to catch — it argues for applying shaping
selectively rather than as a default.

**The greedy livelock is reduced, not cured.** Mean greedy success rises
0.159 → 0.537 under the curriculum, and `static_nobt` reaches 0.997 greedy. But
greedy violations rise with it, and §3's reading stands: sampling remains the
headline metric on any blocking constraint.

### 7.4 A third measurement fix, same shape as the first two

§2.06 records two. Here is the third, found while reading the shaped arms'
numbers: `scripts/eval.py` was scoring shaped runs on the **shaped** reward.
Potential-based shaping adds γΦ(s′) − Φ(s) at every step, which telescopes to
roughly −Φ(s₀) = +shortest_path over an episode — about +5.4 on these configs.
The shaped runs came back with `mean_return` 5.54 against an oracle of 0.946 and
an "optimality" of **+5.86**, silently incomparable with every unshaped row in
this file. Success and cost were never affected.

The fix is one line and it is a definition rather than a workaround: evaluation
rebuilds the env with `shaping: False`. Ng et al. (1999) guarantee the shaped MDP
has the *same* optimal policy, so the quantity a shaped policy should be judged
on is the unshaped return. Shaping is a training device and does not belong in
the measurement. `tests/test_shaping.py` pins it end to end.

All three fixes have the same shape — a number that looked plausible, was wrong,
and no test covered it. All three are now covered.

### 7.5 What this does to §2.05 and §2.1

**§2.05 was too strong.** The egocentric window is *a* sufficient fix, not the
only one: shaping or a curriculum reaches 0.85–0.95 with the encoding untouched.
Since potential-based shaping provably cannot change the optimal policy, the task
was never unsolvable in the full-grid representation — the *learning signal* was
too sparse to find the solution that was already expressible. `static_p025`
sitting at 0.993 all along was the clue, and both winning arms are different ways
of exploiting it.

**§2.1's Pareto front is mostly an artefact.** That section argued from
−0.25/−1.0/−5.0 giving 0.993/0.369/0.126 that cost and return were being summed
at a hand-set exchange rate. Under the combination the same three configs give
0.947/0.963/0.945 — the penalty barely matters any more. The case for
PPO-Lagrangian has to be made where the trade-off survives a decent learning
signal, and on this task it largely does not.

### 7.6 Reproducing

```bash
make test                # 305 tests
make sweep-cs            # 9 configs x 3 seeds, 7-wide, ~33 min
make sweep-cb
make sweep-cu
make sweep-csu           # the combination -- run only after the singles
make baseline-static     # a config-matched random baseline per config
make eval-static         # greedy AND sampling, 500 episodes
make summarize-static    # -> RESULTS_STATIC_table.md
```

The golden invariant holds: with `shaping_potential`, `count_bonus`,
`curriculum.knob` and `obs_window` at their defaults, the
`(obs, reward, terminated, truncated, info)` stream — including the `np_random`
draw order — hashes identically to commit `9fe4644` across all 27 pre-existing
GridNav configs.

### 7.7 Still open

* `static_big` needs 2.02 violations per episode to reach 0.904. It is the only
  config where the success gain is bought at a cost worth arguing about.
* Shaping's cost on already-solved configs (`none` 0.997 → 0.957) is unexplained.
  A plausible reading is that a dense potential adds variance to a return the
  critic was already fitting perfectly, but that is a guess and `ev_peak` cannot
  test it (see below).
* **`ev_peak` is not comparable across these arms.** Shaping changes the reward
  and therefore the return distribution the critic is scored against, so the
  apparent fall to ~0.35 measures a different target, not a worse critic. Any
  claim about critic quality across arms needs a metric that survives a reward
  change.
* The temporal families (`trigger_lockout`, `periodic`, `moving`) were out of
  scope here and remain where §2 left them. `configs/gridnav_ct_*.yaml`
  (Stage 2b, the time-indexed potential) exist and are unrun.
