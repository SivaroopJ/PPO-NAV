# PointMaze — results

Execution of `PLAN_POINTMAZE.md`: continuous-action PPO, then the PointMaze benchmark from
Farama's `gymnasium-robotics`. The first environment in this project that is **not ours**,
which is the whole point — "it works on GridNav" is partly a statement about GridNav.

All numbers measured on this machine, CPU-only, 2 threads per job.
Evaluation is `scripts/eval.py --deterministic`, 200 episodes, seed 0.

---

## 0. Summary

| | |
|---|---|
| Continuous PPO | **Works.** Gaussian head added to the same `ActorCritic`; GridNav path untouched and all its tests still pass. |
| Stage A — Pendulum | **Pass**, 3/3 seeds — after finding that `normalize_reward` was the problem, not the algorithm. §2. |
| Stage B — SB3 on PointMaze | **Pass.** The environment is learnable here. |
| Stage C — ours on PointMaze | **Pass.** Ours matches the oracle to within 0.1 return (104.8 vs 104.9) once observation statistics are shared across envs, §3.1. |
| The interesting finding | **Dense reward + `continuing_task=False` is a perverse objective** — reaching the goal *forfeits* return, and both agents learn to loiter instead. §4. |

Video: `videos/pointmaze_ppo/*.mp4`. Stills: `figures/pointmaze_rollout.png`.
Curves: `figures/pointmaze_return.png`, `figures/pointmaze_length.png`.

---

## 1. What had to be built

Six changes, five small. All verified against `tests/test_core_continuous.py` (12 tests) and
`tests/test_logging.py`, with the whole GridNav suite still green.

| # | change | file |
|---|---|---|
| 1 | Gaussian policy head: `actor_logstd` as a state-independent `nn.Parameter`, `Normal`, `.sum(1)` on log-prob and entropy, `deterministic` → the mean | `ppo/core.py` |
| 2 | Buffer action dtype (`torch.long` truncates a continuous action to 0) | `ppo/buffer.py` |
| 3 | Action-space dispatch, no `.long()` cast in the update | `ppo/train.py` |
| 4 | Assertion relaxed to Discrete **or** 1-D Box | `ppo/utils.py` |
| 5 | Observation normalisation + `±10` clip, statistics saved into the checkpoint | `ppo/utils.py`, `ppo/config.py` |
| 6 | `env_kwargs`, optional-env registration, `gymnasium-robotics` extra | `ppo/config.py`, `pyproject.toml` |
| 7 | **One shared** observation estimate across sub-envs, matching `VecNormalize` | `ppo/utils.py::share_obs_rms` |

`envs/adapters.py` needed **no change** — it already flattens Dict observations, which is the
payoff for `ppo/train.py` never importing `envs`.

### 1.1 The bug that Stage A caught

`RolloutBuffer.minibatches` flattened the action dimension away:

```python
b_actions = self.actions.reshape(-1)          # right for Discrete, wrong for Box
```

On `act_dim=1` the element count is unchanged — the trailing `1` is simply dropped, then
`Normal.log_prob` broadcasts `(B, 1)` against `(B,)` into `(B, B)`, and `.sum(1)` returns a
finite, plausible-looking `(B,)` tensor. Training ran. The critic even fit
(`explained_variance` 0.96). The only symptoms were in the diagnostics:

| | buggy | fixed |
|---|---|---|
| `approx_kl` | **84–98** | 0.001–0.01 |
| `clipfrac` | **1.0** | 0.01–0.10 |
| entropy | **1.4189, constant to 7 dp** | 1.405 → 1.256, falling |

Entropy pinned at exactly `0.5·log(2πe)` — the entropy of a unit Gaussian — was the tell:
`actor_logstd` was receiving no effective gradient, because a clipfrac of 1.0 zeroes it.

This is the reason Stage A exists. Had the first continuous run been PointMaze, the failure
would have been attributed to the maze. Two regression tests now cover it, including one
asserting the invariant directly: **before any gradient step, `exp(new_logp − old_logp)` must
be exactly 1 for every sample.**

---

## 2. Stage A — Pendulum-v1 (the gate)

1M steps, 3 seeds, `configs/pendulum.yaml`. Evaluated on the true (un-normalised) reward.

| policy | seed 1 | seed 2 | seed 3 | mean |
|---|---|---|---|---|
| random | −1238.9 | | | |
| ours, `normalize_reward: true`, per-env obs stats | −920.5 | −244.8 | −1083.9 | −749.7 |
| ours, `normalize_reward: false`, per-env obs stats | −212.7 | −201.2 | −218.2 | −210.7 |
| **ours, + shared obs stats (current)** | **−160.3** | **−207.9** | **−158.0** | **−175.4** |
| SB3 (oracle), same config | −161.9 | −160.2 | −203.9 | −175.3 |

**Gate passed, 3/3, target ≥ −250**, and the mean now matches the oracle to 0.1 — but only
after the second row was explained.

The first configuration failed on two of three seeds, and the obvious conclusion — "the
Gaussian head is subtly wrong" — was the wrong one. Mechanism first: **the standard deviation
collapses.** Derived from logged entropy (`σ = exp(entropy − 1.4189)`), against SB3's directly
logged `std`:

| progress | ours seed 1 | ours seed 2 | ours seed 3 | SB3 |
|---|---|---|---|---|
| iter 1 | 0.99 | 0.99 | 0.99 | — |
| 10% | 0.55 | 0.51 | 0.60 | — |
| 30% | 0.24 | 0.21 | 0.28 | — |
| **final** | **0.094** | **0.083** | **0.108** | **0.241** |

Ours passed through SB3's *final* exploration level at 30% of training and kept shrinking,
converging confidently to a poor policy. By the end `approx_kl` was 3e-4 and `clipfrac` 0.0 —
the updates had stopped doing anything. `ent_coef` is 0.0 on both sides, so that was not the
difference.

**The cause was `normalize_reward`.** One controlled run settled it: the same seed, same code,
the flag off, scored **−212.7 instead of −920.5**. Confirmed on the other two seeds.

Why it hurts here and not in SB3: gymnasium's `NormalizeReward` is a **per-sub-env** wrapper,
so each of the four envs maintains its own running estimate of the return scale and they
disagree — the agent sees the same reward scaled four different ways, and the disagreement is
largest early, exactly when the policy is deciding how much to explore. SB3's `VecNormalize`
keeps **one shared** estimate across all envs. Observation normalisation has the same split
(ours per-sub-env, SB3's shared) but is far more forgiving, because Pendulum's observations
are bounded and quickly stationary while its returns are not.

`configs/pendulum.yaml` now sets `normalize_reward: false`, with that reasoning recorded in
the file. **This is why the gate exists.** The flaw was in a config default, it cost two of
three seeds, and it would have been invisible on PointMaze — whose config never had reward
normalisation on — right up until someone enabled it on a harder maze.

The same per-sub-env split was then fixed on the **observation** side (§3.1), which closed the
remaining gap: −210.7 → −175.4, against the oracle's −175.3.

> **A methodology note that changed the conclusion.** The first SB3 Pendulum evaluation scored
> −1232/−1302/−1446, i.e. no better than random, which would have "proved" our implementation
> superior. It was wrong: `scripts/eval.py` was not restoring SB3's `VecNormalize`
> statistics, so the oracle was being fed raw observations it never trained on. Fixing that
> moved SB3 from −1300 to −160. **A handicapped oracle is worse than no oracle** — it
> validates whatever you already believe. The same fix changed the PointMaze numbers too
> (§3), and it is the exact failure our own `obs_rms` checkpointing was designed to prevent.

---

## 3. Stages B and C — PointMaze UMaze (dense, episodic)

`PointMaze_UMazeDense-v3`, `continuing_task=False`, 1M steps, 3 seeds each.

| policy | return | success | mean length |
|---|---|---|---|
| random | 47.7 ± 26.2 | 22.0% | 265.8 |
| SB3 (oracle) seed 1 | 104.5 ± 69.0 | 28.5% | 225.7 |
| SB3 seed 2 | 96.5 ± 60.2 | 31.5% | 224.5 |
| SB3 seed 3 | 113.6 ± 56.8 | 25.5% | 241.4 |
| **ours seed 1** | 104.2 ± 54.8 | 29.0% | 241.5 |
| **ours seed 2** | 105.9 ± 55.2 | 25.5% | 243.5 |
| **ours seed 3** | 104.4 ± 58.5 | 27.0% | 234.3 |
| | **ours mean 104.8** | **27.2%** | 239.8 |
| | *(SB3 mean 104.9)* | *(28.5%)* | *(230.5)* |

**Stage C passes.** Both roughly double the random return, and ours matches the oracle to
0.1 return and 1.3 points of success rate. `figures/pointmaze_return.png` shows the two curves
overlapping for essentially the whole run.

### 3.1 Sharing the observation statistics

gymnasium's `NormalizeObservation` is a **per-env** wrapper, so 8 parallel envs kept 8
independent running means and each normalised using statistics drawn from an eighth of the
data. SB3's `VecNormalize` keeps one shared estimate. Closing that gap moved both benchmarks:

| | Pendulum (mean) | PointMaze return | PointMaze seed spread |
|---|---|---|---|
| per-env statistics | −210.7 | 92.9 | **81.7 – 107.2** (25.5) |
| **shared statistics** | **−175.4** | **104.8** | **104.2 – 105.9** (1.7) |
| SB3 | −175.3 | 104.9 | 96.5 – 113.6 (17.1) |

The seed spread is the striking part: **25.5 → 1.7**. Eight disagreeing normalisers are an
extra source of run-to-run variance that has nothing to do with the algorithm, and removing it
made three seeds land within 1.7 return of each other — tighter than the oracle's own spread.

The obvious implementation, `gym.wrappers.vector.NormalizeObservation`, is **not usable here**:
it asserts `autoreset_mode in {AutoresetMode.NEXT_STEP}`, and this project runs `SAME_STEP`,
without which there is no `infos["final_obs"]` and no truncation bootstrapping. Instead
`share_obs_rms()` hands every sub-env wrapper the same `RunningMeanStd` instance after the
vector env is built; `update` mutates in place, so the 8 updates per vector step accumulate
into one estimate — the same quantity `VecNormalize` maintains, updated 8 times with one
sample each rather than once with 8. It asserts `SyncVectorEnv`, because `AsyncVectorEnv`
would give each process its own copy of the "shared" object and silently reintroduce the bug.

---

## 4. The finding: return and task success are misaligned

PointMaze's dense reward is `exp(−distance)` per step, in `(0, 1]` — **always positive, with
no step penalty.** Under `continuing_task=False`, reaching the goal *terminates the episode*.

So reaching the goal **forfeits all remaining reward**. A policy that parks just outside the
0.45 goal radius and idles for 300 steps scores far more than one that finishes in 27. The
return being maximised is not the task.

Both agents learn exactly that. SB3, the known-correct implementation, gets a success rate of
28.5% — barely above random's 22% — while more than doubling random's return. Mean episode
length sits around 230 of a possible 300.

The clinching evidence is that **every change that improved the optimiser lowered the success
rate**, on both implementations independently:

| | return | success |
|---|---|---|
| SB3 seed 3, handicapped (no obs stats at eval) | 40.6 | **88.5%** |
| SB3 seed 3, correctly evaluated | 113.6 | 25.5% |
| ours, per-env obs statistics | 92.9 | **33.7%** |
| **ours, shared obs statistics (better optimiser)** | **104.8** | **27.2%** |

Fixing our normalisation raised return by 12 and *cost* 6.5 points of goal-reaching, landing
on SB3's numbers from the opposite side. Two implementations, two different changes, same
trade: the better the optimiser, the more reliably it finds the loitering exploit and the less
often it finishes the task. That is about as direct a demonstration as one could ask for that
the reward and the task have come apart.

**Consequence for reading these results:** return is the right metric for judging *the
optimiser*, and the wrong metric for judging *the agent*. Both are reported above for that
reason. It is also why `figures/pointmaze_length.png` is worth more than it looks — length is
the one quantity both implementations log comparably.

`figures/pointmaze_success.png` makes the tension visible on our side, where per-episode
success is logged: the goal-reaching rate **collapses from 0.36 to 0.11** over the first 110k
steps while the agent learns to sit near the goal, stays below the random baseline until
~200k, and only then climbs to ~0.42. Return rises monotonically throughout. The two metrics
flatly disagree about whether the first 200k steps were progress.

One more wrinkle: that training curve is a *sampling* policy and reads ~0.42, while greedy
evaluation of the same checkpoints gives 27.2%. Exploration noise is helping the agent finish
— the same greedy-vs-sampling inversion `RESULTS.md` §3 reports for GridNav hazards, and the
same diagnosis: when noise is load-bearing for task completion, the policy has not learned to
complete the task.

**Fixes, for anyone continuing:** use `continuing_task=True` (the env's default, where a
fixed 300-step horizon makes cumulative `exp(−d)` a sensible objective and the respawning goal
rewards repeated reaching), or add a step penalty, or move to the sparse variant
`PointMaze_UMaze-v3` where return *is* time-in-goal. The sparse variant is Stage D and is
expected to be hard for vanilla PPO — that difficulty is the result, not a failure.

---

## 5. Video and stills

```bash
make record-pointmaze CKPT='runs/PointMaze*ppo_pointmaze*1*/model.pt'   # 4 mp4 clips
make sheet-pointmaze  CKPT='runs/PointMaze*ppo_pointmaze*1*/model.pt'   # contact sheet
```

**`figures/pointmaze_rollout.png` is the best evidence in this document for §4**, and it was
not staged — it is just seed 1, episode 0, greedy, every tenth frame.

The green ball drives straight at the red goal and is touching it by **t = 50**. Then it stops.
For the next 120 frames the action decays to `[-0.00, +0.00]`, the ball does not move, and the
return climbs by a steady +5.68 per ten steps: `G = +22.72` at t=50, `+56.59` at t=110,
`+90.71` at t=170. It is parked just outside the 0.45 termination radius, farming `exp(−d)`
forever. Ending the episode would stop the income.

That is the loitering exploit, visible frame by frame. A policy optimising the task would have
finished at t≈27 with a return near 16 — a *worse* score by the metric it is trained on.

**Rendering needed a discovery.** MuJoCo has no window on a headless box. `MUJOCO_GL=osmesa`
fails (no `libOSMesa`, and installing it needs root); `glfw` fails (no display). `egl` works —
**but only with the GPUs visible.** The Makefile exports `CUDA_VISIBLE_DEVICES=""` globally,
which hides the devices from EGL's enumeration and breaks rendering. The `record-pointmaze`
and `sheet-pointmaze` targets deliberately undo it.

There is a pleasing irony here: the Tesla K80s cannot run a single PyTorch kernel (§ `GPU_NOTES.md`
— compute capability 3.7 against a torch built for `sm_75`+), but they render the maze fine.
OpenGL does not care how old the card is.

---

## 6. Corrections to `PLAN_POINTMAZE.md`

Written before anything was installed; five things it got wrong or missed.

1. **`info["success"]` does exist.** The plan said success would have to be derived from
   `d ≤ 0.45`. PointMaze emits `info["success"]` directly — but under `"success"`, not
   GridNav's `"is_success"`, and `Logger` read only the latter. That produced a flat-zero
   success curve on PointMaze: the project's **third** missing-series incident, and once
   again it looked exactly like "the agent never succeeds" rather than like a bug. Fixed,
   with a test covering both keys; the runs were repeated to regenerate the series.
2. **The action space is `Box(-1, 1, (2,), float32)`**, not float64.
3. **`reset_target=True`** is also a default, and it is what makes the goal respawn under
   `continuing_task`.
4. **The plan did not anticipate §4** — that dense reward plus episodic termination makes
   return a perverse objective. This is the most interesting thing in this document and it
   was found by measurement, not by reading the source.
5. **`ppo/train.py` needed the registration hook.** It deliberately never imports `envs`, so
   a PointMaze id reached `gym.make` with nothing registered and died with a bare
   "Environment `PointMaze_UMazeDense` doesn't exist", which reads like a typo.

Also worth recording: `--env-kwargs continuing_task False` on the CLI gave the **string**
`"False"`, which is truthy, so PointMaze silently ran as a continuing task. The tell was a
random baseline reporting 25% success alongside a mean episode length of exactly 300.0 —
an episode that reaches the goal must end before the limit, so both could not be true. Fixed
in `ppo.config.coerce_env_kwargs`.

---

## 7. Reproducing

```bash
uv pip install --python .venv/bin/python -e ".[robotics]"

make pendulum                                  # Stage A, 3 seeds
make sb3-pointmaze                             # Stage B oracle, 3 seeds
make baseline-pointmaze                        # random reference
make pointmaze                                 # Stage C, ours, 3 seeds
make plot-pointmaze

python scripts/eval.py --checkpoint 'runs/<run>/model.pt' --episodes 200 --seed 0 --deterministic
make record-pointmaze CKPT='runs/<run>/model.pt'
```

Roughly 25 minutes per 3-seed set with the seeds run in parallel, ~2000 SPS per job.
