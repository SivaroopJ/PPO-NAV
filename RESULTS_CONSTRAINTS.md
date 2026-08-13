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
episode continues. **`explained_variance` peaks between 0.40 and 0.95, with 11 of
14 configs above 0.66.** The critic can fit these returns. That was the whole
argument for the design, and it is the most important number in this document.

Three further findings, none of them anticipated:

* **A harsher penalty buys almost no safety and destroys the task.** Going from
  −0.25 to −5.0 moves cost only 1.42 → 0.84 while success collapses 98.8% → 10.8%.
  This is the argument for constrained RL over reward shaping, in miniature.
* **A faster-moving constraint is easier, not harder** (100% / 70% / 60% success
  at `move_every` 1 / 2 / 4) — the same no-drift mechanism found independently on
  the dynamic-goal branch.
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

## 2. Results — 14 configs, 3 seeds each, training (sampling) policy

Sorted by success. `cost` is violations per episode; these configs set
`n_hazards: 0`, so cost has exactly one source.

| config | constraint | success | cost | ev_peak | return |
|---|---|---|---|---|---|
| `ppo_c_none` (control) | — | **0.995** | 0.00 | 0.938 | +0.946 |
| `ppo_c_moving_k1` | moving, every step | **1.000** | 0.22 | 0.405 | +0.770 |
| `ppo_c_static_p025` | static, penalty −0.25 | 0.988 | 1.42 | 0.662 | +0.543 |
| `ppo_c_moving_k2` | moving, every 2 | 0.703 | 0.81 | 0.740 | −0.329 |
| `ppo_c_moving_k4` | moving, every 4 | 0.597 | 0.92 | 0.659 | −0.577 |
| `ppo_c_static_nobt` | static, **no bounce** | 0.500 | 0.70 | 0.787 | −0.473 |
| `ppo_c_static_bt2` | static, backtrack 2 | 0.416 | 0.80 | 0.703 | −0.691 |
| `ppo_c_static_bt3` | static, backtrack 3 | 0.374 | 0.74 | 0.725 | −0.687 |
| `ppo_c_static` | static, backtrack 1 | 0.344 | 0.91 | 0.769 | −0.894 |
| `ppo_c_static_freeze2` | static + 2-step freeze | 0.300 | 0.81 | 0.750 | −0.849 |
| `ppo_c_periodic_4_1` | periodic 1-in-4 | 0.274 | 0.24 | 0.899 | −0.355 |
| `ppo_c_periodic_6_3` | periodic 3-in-6 | 0.213 | 0.36 | 0.922 | −0.502 |
| `ppo_c_static_big` | static, 2×2 blocks | 0.157 | 0.65 | 0.946 | −0.873 |
| `ppo_c_static_p5` | static, penalty −5.0 | 0.108 | 0.84 | 0.852 | −4.325 |

Random baselines, measured on the **same** configs (not `RESULTS.md`'s 5×5 0.177,
which would be meaningless here):

| config | random success | random cost |
|---|---|---|
| `gridnav_c_none` | 0.299 | 0.00 |
| `gridnav_c_static` | 0.285 | 1.77 |

`trigger_lockout` rows are retraining after the observation fix in `e0c08f7` and
will be filled in when they land.

### 2.1 The penalty sweep is the headline

| penalty | success | cost | return |
|---|---|---|---|
| −0.25 | 0.988 | **1.42** | +0.543 |
| −1.0 | 0.344 | 0.91 | −0.894 |
| −5.0 | **0.108** | 0.84 | −4.325 |

A 20× increase in penalty reduces violations by **41%** and reduces success by
**89%**. The mild penalty produces an agent that reaches the goal almost always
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

* `trigger_lockout` rows pending the retrain (§2).
* The SB3 oracle has not yet been run on the constrained configs. The env is new,
  so it should be, exactly as GridNav-v0 was — `make sweep-constraints-sb3`.
* §2.1 is an argument for PPO-Lagrangian and not an implementation of one. The
  cost signal reaches `episodes.csv` and `charts/episodic_cost`; nothing reads it
  during training. That remains the natural next step.
