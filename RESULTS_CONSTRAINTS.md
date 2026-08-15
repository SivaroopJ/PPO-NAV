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

Five further findings, none of them anticipated:

* **A harsher penalty buys almost no safety and destroys the task.** Going from
  −0.25 to −5.0 moves cost only 1.41 → 0.85 while success collapses 98.9% → 13.1%.
  This is the argument for constrained RL over reward shaping, in miniature.
* **A faster-moving constraint is easier, not harder** (100% / 70% / 60% success
  at `move_every` 1 / 2 / 4) — the same no-drift mechanism found independently on
  the dynamic-goal branch.
* **The lockout horizon gives a clean monotone ladder** — 0.999 / 0.705 / 0.319 /
  0.182 success at T = 5 / 10 / 20 / episode — but **seeing the lockout state is
  worth nothing**: the deliberately blind control scores *higher* (§2.0).
* **The absolute numbers are observation-limited, not budget-limited.** Doubling
  the budget moves success 0.340 → 0.397 while the random baseline moves 0.285 →
  0.362, so the margin *shrinks*. The same constraint under a 5×5 **egocentric**
  window reaches **0.994 with 23× fewer violations** — and the 2×2 shows it is the
  window, not the frame stacking (§2.05). This is the most consequential finding
  of the week and it reframes the rest of this file.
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
| `ppo_c_moving_k1` | moving, every step | **1.000** | 0.22 | +0.761 | 1.000 | 0.19 | 0.405 |
| `ppo_c_lock_t5` | lockout, 5 steps | **0.999** | 0.13 | +0.810 | 0.776 | 0.14 | 0.600 |
| `ppo_c_none` (control) | — | 0.997 | 0.00 | **+0.995** | 0.997 | 0.00 | 0.938 |
| `ppo_c_static_p025` | static, penalty −0.25 | 0.989 | **1.41** | +0.553 | 0.759 | 8.29 | 0.662 |
| `ppo_c_moving_k2` | moving, every 2 | 0.720 | 0.79 | −0.356 | 0.673 | 0.75 | 0.740 |
| `ppo_c_lock_t10` | lockout, 10 steps | 0.705 | 0.30 | +0.131 | 0.133 | 0.30 | 0.729 |
| `ppo_c_moving_k4` | moving, every 4 | 0.583 | 0.84 | −0.603 | 0.421 | 1.21 | 0.659 |
| `ppo_c_static_nobt` | static, **no bounce** | 0.517 | 0.67 | −0.497 | 0.155 | 0.64 | 0.787 |
| `ppo_c_static_bt2` | static, backtrack 2 | 0.423 | 0.70 | −0.667 | 0.077 | 3.05 | 0.703 |
| `ppo_c_static_bt3` | static, backtrack 3 | 0.384 | 0.63 | −0.646 | 0.075 | 2.68 | 0.725 |
| `ppo_c_static` | static, backtrack 1 | 0.340 | 0.87 | −0.962 | 0.053 | 4.25 | 0.769 |
| `ppo_c_static_freeze2` | static + 2-step freeze | 0.321 | 0.68 | −0.782 | 0.061 | 1.42 | 0.750 |
| `ppo_c_lock_t20` | lockout, 20 steps | 0.319 | 0.30 | −0.389 | 0.063 | 0.23 | 0.757 |
| `ppo_c_periodic_4_1` | periodic 1-in-4 | 0.289 | 0.27 | −0.396 | 0.119 | 0.12 | 0.899 |
| `ppo_c_lock_ep_blind` | lockout, episode, **unobserved** | 0.238 | 0.46 | −0.657 | 0.049 | 0.60 | 0.895 |
| `ppo_c_periodic_6_3` | periodic 3-in-6 | 0.224 | 0.34 | −0.555 | 0.090 | 0.20 | 0.922 |
| `ppo_c_lock_ep` | lockout, episode | 0.182 | 0.33 | −0.602 | 0.043 | 0.74 | 0.933 |
| `ppo_c_static_big` | static, 2×2 blocks | 0.177 | 0.82 | −1.127 | 0.047 | 4.30 | 0.946 |
| `ppo_c_static_p5` | static, penalty −5.0 | 0.131 | 0.85 | −4.820 | 0.047 | 3.05 | 0.852 |

Random baselines, measured on the **same** configs (not `RESULTS.md`'s 5×5 0.177,
which would be meaningless here):

| config | random success | random cost |
|---|---|---|
| `gridnav_c_none` | 0.299 | 0.00 |
| `gridnav_c_static` | 0.285 | 1.77 |

So `ppo_c_static` reaches 0.340 success at 0.87 violations against random's 0.285
at 1.77: **more goals reached with half the violations.** That is real constraint
learning, and it is invisible in the greedy column.

### 2.0 The lockout horizon is a clean monotone ladder

Constraint type (b) — "valid till episode end, or valid until T time steps" —
gives exactly the ordering you would hope for, and it is the cleanest result in
this file:

| `lockout_horizon` | 5 | 10 | 20 | episode (∞) |
|---|---|---|---|---|
| sampling success | **0.999** | 0.705 | 0.319 | 0.182 |
| violations/ep | 0.13 | 0.30 | 0.30 | 0.33 |
| optimality | +0.810 | +0.131 | −0.389 | −0.602 |

A 5-step lockout is essentially free: the agent waits it out. Beyond ~20 steps —
about half of a 48-step episode — waiting stops being affordable and the agent
must route around instead, which it largely fails to do.

**Seeing the lockout state is worth nothing here.** `ppo_c_lock_ep_blind`, which
is deliberately denied all three constraint planes, scores 0.238 against
`ppo_c_lock_ep`'s 0.182 — *better*, not worse. The observing agent does hold
lower cost (0.33 against 0.46), so it is trading goals for safety rather than
simply being worse. Two readings are consistent with the data: once armed, "12
cells are now walls" is information the agent also gets from being bounced, and
the extra planes cost 192 input dimensions (320 against 128) for it. This is a
null result on observability, and worth stating plainly — it was not the expected
one, and it survives the trigger-plane fix in §4 that made the lockout learnable
at all.

### 2.05 The numbers are not budget-limited — but they are observation-limited

The partial-observability branch trains the **same** static constraint and
reaches 0.998 success at 0.04 violations, against `ppo_c_static`'s 0.340 and
0.87. It differs in four ways: 2M steps rather than 1M, `max_steps: 64` rather
than 48, a 5×5 egocentric window rather than the full grid, and 4 stacked frames
rather than 1.

`gridnav_c_static_long` isolates the first two — the identical constraint and the
identical full-grid observation, re-run at 2M/64:

| config | steps / max_steps | success | cost | random success on the same config |
|---|---|---|---|---|
| `ppo_c_static` | 1M / 48 | 0.340 | 0.87 | 0.285 |
| `ppo_c_static_long` | **2M / 64** | 0.397 | 0.87 | **0.362** |

Success rises from 0.340 to 0.397, but so does the random baseline, from 0.285 to
0.362 — a longer episode gives a random walker more chances too. Measured against
its own baseline the longer run is *worse*: a margin of +0.035 against +0.055.

**So budget is not the limiting factor.** The 2×2 that separates the remaining
two variables has now run (`RESULTS_PARTIAL_OBS.md` §2.4), on this identical
constraint, sampling policy, 500 episodes:

| observation | frame_stack | success | violations/ep |
|---|---|---|---|
| full grid | 1 | 0.397 | 0.87 |
| full grid | 4 | 0.475 | 0.85 |
| **5×5 egocentric window** | **1** | **0.994** | **0.037** |
| **5×5 egocentric window** | **4** | **0.998** | **0.043** |

**The observation is the entire effect, and it is the window rather than the
memory.** Holding `frame_stack` fixed, the window is worth +0.597 and +0.523 of
success; holding the observation fixed, frame stacking is worth +0.078 and
+0.004. Violations fall 23-fold.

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

### 2.1 The penalty sweep is the headline

Evaluation, sampling policy, 500 episodes — the same three configs differing only
in `constraint.penalty`:

| penalty | success | cost | optimality |
|---|---|---|---|
| −0.25 | **0.989** | **1.41** | +0.553 |
| −1.0 | 0.340 | 0.87 | −0.962 |
| −5.0 | **0.131** | 0.85 | −4.820 |

A 20× increase in penalty reduces violations by **40%** and reduces success by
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
stay in the region) reaches **0.500** success against `ppo_c_static`'s 0.344, at
a similar cost (0.70 vs 0.91). Deepening the bounce barely matters:
`backtrack_steps` 1 / 2 / 3 gives 0.344 / 0.416 / 0.374, which is flat within
seed noise. So difficulty comes from *being unable to pass*, not from how far
back you are thrown.

---

## 3. Greedy evaluation livelocks, and why that is not a bug

Evaluated greedily, `ppo_c_static` scores **5.3% success with 4.25 violations per
episode** — far *worse* than the 28.5% random baseline. Sampling on the same
checkpoints gives 34–39% success with **0.74–0.93 violations**, better than random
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
make test                                   # 189 tests, 82 of them new
make sweep-constraints                      # 19 configs x 3 seeds, 7-wide, ~1.5 h
make baseline-constraints                   # a random baseline per config
make eval-constraints                       # greedy AND sampling, 500 episodes
make summarize-constraints                  # the table in section 2
```

The `kind: none` control is byte-identical to commit `3d65930` — transition
stream, `np_random` draw order, plane layout and observation shape — verified
against a clean worktree across five configurations. Every number in `RESULTS.md`
remains reproducible.

## 6. Open

* The SB3 oracle has not yet been run on the constrained configs. The env is new,
  so it should be, exactly as GridNav-v0 was — `make sweep-constraints-sb3`.
* §2.1 is an argument for PPO-Lagrangian and not an implementation of one. The
  cost signal reaches `episodes.csv` and `charts/episodic_cost`; nothing reads it
  during training. That remains the natural next step.
