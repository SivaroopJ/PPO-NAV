# RESULTS — partial observability on GridNav

Week 2, task 4 (`PLAN_Week2.md` §7). Branch `feat/gridnav-partial-obs`.

`env.obs_window = w` replaces the full-grid observation with a `w × w` egocentric
crop. The agent plane is dropped — the agent is always the crop centre — and an
`in_bounds` plane replaces it, so the edge of the world is distinguishable from a
wall. `Args.frame_stack` is the memory arm to compare against: an MLP has no
recurrence, so a windowed agent cannot remember where it has already looked.

8×8 grid, `max_steps: 64`, 2M steps, 3 seeds, evaluated over 500 episodes at
seed 0. Every unconstrained arm shares one random baseline — the window changes
what the *agent* sees, not the dynamics, so a random policy is unaffected by it:
**0.381 success, −0.126 optimality**, measured over 2000 episodes.

---

> **The headline of this branch is §2.4, not §1.** The window/frame-stack
> factorial there shows a 5×5 egocentric observation takes constraint-avoidance
> from 0.397 success to 0.994 and cuts violations 23-fold, while frame stacking
> contributes essentially nothing. A smaller observation is dramatically better,
> for a reason: translation invariance.

## 0. The prediction, and how it was wrong

`PLAN_Week2.md` §7.4 and the config headers recorded a prediction before any of
these runs started:

> w=3 sees 9 of 64 cells and the goal about 14% of steps, so it should sit near
> its own random baseline. w=7 covers 49 of 64 and should approach the control.
> w=5 is where the boundary should fall, and is the run to read first.

**The first clause is wrong and the rest is uninteresting.** A 3×3 window does
not collapse to random — it reaches **0.813 greedy success against a 0.381
baseline**, and 0.998 once four frames are stacked. There is no boundary at w=5;
every window from 3 upward solves the task.

The prediction confused *finding the goal* with *finding it efficiently*. An
agent that cannot see the goal can still search systematically, and 64 steps on a
64-cell grid is enough budget to do so. What partial observability costs is not
success but **path length**, and the metric that shows it is optimality.

---

## 1. Results

Greedy policy (sampling agrees to within 0.01 on every row here — unlike the
constraint branch, there is no livelock, because these policies converge).

| window | frame_stack | success | **optimality** | ev_peak | obs dim |
|---|---|---|---|---|---|
| full | 1 | 0.996 | **0.993** | 0.988 | 128 |
| full | 4 | 0.986 | 0.977 | 0.993 | 512 |
| 7 | 1 | 1.000 | 0.992 | 0.860 | 98 |
| 7 | 4 | 1.000 | **0.995** | 0.893 | 392 |
| 5 | 1 | 1.000 | 0.966 | 0.643 | 50 |
| 5 | 4 | 1.000 | 0.971 | 0.668 | 200 |
| 3 | 1 | 0.813 | **0.618** | 0.398 | 18 |
| 3 | 4 | 0.998 | **0.892** | 0.398 | 72 |
| random policy | — | 0.381 | −0.126 | — | — |

Plus the combination arm, expressible only because this branch inherits the
constraint engine: `w=5`, `frame_stack=4`, **and** the `static` constraint from
`configs/gridnav_c_static.yaml` — 0.992 success, 0.949 optimality, **0.001
violations per episode**.

---

## 2. Reading it

### 2.1 Optimality degrades monotonically; success does not

| window | full | 7 | 5 | 3 |
|---|---|---|---|---|
| success | 0.996 | 1.000 | 1.000 | 0.813 |
| optimality | 0.993 | 0.992 | 0.966 | 0.618 |

Success is flat at ~1.0 until the window drops to 3×3. Optimality falls
smoothly the whole way. That is the honest shape of the effect: the agent keeps
reaching the goal, it just takes longer to find it, and each extra step costs
`step_penalty` = −0.01. At w=3 the agent needs roughly 1.6× the optimal path.

Reporting success alone would have made this look like a null result. It is not
a null result; the metric was wrong.

### 2.2 Frame stacking helps only where memory is the binding constraint

| window | fs=1 optimality | fs=4 optimality | change |
|---|---|---|---|
| full | 0.993 | 0.977 | **−1.6%** |
| 7 | 0.992 | 0.995 | +0.3% |
| 5 | 0.966 | 0.971 | +0.5% |
| 3 | **0.618** | **0.892** | **+44%** |

Exactly the predicted shape, and the one part of the prediction that held. At
w=3 stacking is transformative (+44% optimality, success 0.813 → 0.998); at w≥5
it is noise; at full observability it is mildly *harmful*, which is what you
expect from quadrupling the input width of an already-Markov observation for no
information gain.

### 2.3 The critic degrades even where the policy does not

`ev_peak` is the cleanest single indicator of partial observability in the table:

| window | full | 7 | 5 | 3 |
|---|---|---|---|---|
| ev_peak | 0.988 | 0.860 | 0.643 | 0.398 |

It falls monotonically and much faster than either success or optimality. The
value function is being asked to predict discounted return from an observation
that does not determine it, and it cannot. At w=5 the *policy* is still optimal
(1.000 success, 0.966 optimality) while the critic explains only 64% of return
variance.

**Frame stacking does not fix this.** At w=3 it lifts optimality by 44% while
leaving `ev_peak` at 0.398 → 0.398, unmoved to three decimal places. Four stacked
3×3 views carry enough to *act* better — the agent can tell which way it has been
walking and avoid retracing — but not enough to *predict return*, which needs to
know where the goal is. Policy and value are limited by different things here,
and only one of them is repaired by a short memory.

### 2.4 The combination arm

`w=5` + `frame_stack=4` + the `static` constraint reaches 0.992 success at
**0.001 violations per episode** (greedy) — a policy that has essentially learned
to never touch the constrained region while navigating on a partial view.

This is far better than `RESULTS_CONSTRAINTS.md`'s `ppo_c_static`, which reaches
0.340 success at 0.87 violations on the *same constraint*. Four things differ: 2M
steps rather than 1M, `max_steps: 64` rather than 48, a 5×5 window rather than
the full grid, and 4 stacked frames rather than 1. A budget control and a 2×2
separate them. Sampling policy, 500 episodes, identical constraint throughout:

| observation | frame_stack | success | violations/ep | optimality |
|---|---|---|---|---|
| full grid | 1 | 0.397 † | 0.87 | −0.898 |
| full grid | 4 | 0.475 | 0.85 | −0.855 |
| **5×5 window** | **1** | **0.994** | **0.037** | **+0.914** |
| **5×5 window** | **4** | **0.998** | **0.043** | **+0.911** |
| random policy | — | 0.362 | 2.05 | −2.317 |

† `gridnav_c_static_long`, the budget control: the constraint config re-run at
this exact 2M/64 budget with the full-grid observation. It reaches 0.397 against
its own random baseline of 0.362 — a *smaller* margin than the 1M/48 run's 0.340
against 0.285. **Budget is not the limiting factor.**

**The window is the whole effect.** Holding `frame_stack` fixed, going full-grid →
window moves success by **+0.597** (fs=1) and **+0.523** (fs=4). Holding the
observation fixed, going fs=1 → fs=4 moves it by +0.078 (full) and +0.004
(window). Violations fall 23-fold, 0.87 → 0.037.

The mechanism is translation invariance. An egocentric crop makes "there is a
forbidden cell to my left" one input pattern meaning the same thing everywhere on
the grid. The full-grid encoding places regions that are *resampled every
episode* at absolute positions, so the policy must learn a position-dependent map
instead of a local avoidance rule — and it largely does not.

This is the most consequential result of the week, and it arrived from the wrong
direction: this branch was built to measure what partial observability *costs*,
and its largest effect is a case where a strictly smaller observation is
enormously better. It also reframes `RESULTS_CONSTRAINTS.md`, whose numbers
measure those constraints under an absolute-coordinate observation — the wrong
representation for them.

---

## 3. What broke

**`eval.py` did not know about `frame_stack`.** It builds a single
non-vectorised env and so does not go through `make_env`, so every `fs4`
checkpoint failed to load with a `state_dict` shape mismatch and four rows of
this table were blank. That was the *good* failure mode — the bad one would have
been an observation of the same width carrying different content, which would
have scored silently wrong. Fixed by reading `frame_stack` from the checkpoint
and rebuilding the same wrapper stack; pinned by
`test_eval_rebuilds_the_frame_stack_from_the_checkpoint`.

**Scripts in a git worktree imported another branch's `envs/`.** `python -m
ppo.train` puts CWD on `sys.path`, so training was correct, but `python
scripts/eval.py` puts `scripts/` there and then falls through to site-packages,
where the editable install points at whichever checkout last ran `make setup`.
Every evaluation on this branch and the dynamic-goal branch failed at once with
`GridNavConfig.__init__() got an unexpected keyword argument 'goal_move_mode'`.
It only surfaced because the branches had diverged enough for the kwargs to stop
matching; had they diverged only in *behaviour*, the numbers would simply have
been wrong. Fixed in `d809020`.

---

## 4. Reproducing

```bash
make test                       # 255 tests, 37 of them for this branch
make sweep-partial-obs          # 9 configs x 3 seeds at 2M steps, 7-wide
make baseline-partial-obs       # one shared random baseline
make summarize-partial-obs
```

`obs_window: null` is byte-identical to commit `3d65930` — transition stream,
`np_random` draw order, plane layout and observation shape — verified against a
clean worktree. `RESULTS.md` remains reproducible.

## 5. Open

* No recurrent policy. A GRU is the principled answer to a POMDP, and the
  measurement that would justify one is §2.3: the critic, not the policy, is what
  a 3×3 window breaks. Frame stacking repairs the policy and leaves the critic at
  0.398, so a recurrent *value* function is the targeted experiment.
* Windows below 3 are not expressible (`obs_window >= 3` is enforced). w=1 —
  the agent sees only its own cell and the in-bounds mask — would be the true
  floor, and is a one-line config change if the ladder is worth extending down.
