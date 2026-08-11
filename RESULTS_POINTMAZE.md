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
| Stage C — ours on PointMaze | **Pass.** Ours matches the oracle: return within seed noise, success rate slightly ahead. |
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

| policy | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| random | −1238.9 | | |
| ours, `normalize_reward: true` | −920.5 | −244.8 | −1083.9 |
| **ours, `normalize_reward: false`** | **−212.7** | **−201.2** | **−218.2** |
| SB3 (oracle), same config | −161.9 | −160.2 | −203.9 |

**Gate passed, 3/3, target ≥ −250** — but only after the second row was explained.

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
| **ours seed 1** | 81.7 ± 61.8 | **42.5%** | 194.7 |
| **ours seed 2** | 107.2 ± 54.3 | 24.0% | 244.8 |
| **ours seed 3** | 89.7 ± 53.0 | 34.5% | 227.1 |
| | **mean 92.9** | **33.7%** | |
| | *(SB3 mean 104.9)* | *(SB3 mean 28.5%)* | |

**Stage C passes.** Both roughly double the random return; SB3 is modestly ahead on return
(104.9 vs 92.9, within the spread of three seeds), ours is ahead on goal-reaching (33.7% vs
28.5%). `figures/pointmaze_return.png` shows the two curves rising together from the random
baseline, with SB3's slightly above ours for most of training.

Contrast with Pendulum, where the same implementation trailed the oracle badly: whatever
causes that is not biting here.

---

## 4. The finding: return and task success are misaligned

PointMaze's dense reward is `exp(−distance)` per step, in `(0, 1]` — **always positive, with
no step penalty.** Under `continuing_task=False`, reaching the goal *terminates the episode*.

So reaching the goal **forfeits all remaining reward**. A policy that parks just outside the
0.45 goal radius and idles for 300 steps scores far more than one that finishes in 27. The
return being maximised is not the task.

Both agents learn exactly that. The evidence is in the numbers above: SB3, the known-correct
implementation, gets the *highest* return of anything measured (104.9) and a success rate of
28.5% — barely above random's 22%. Mean episode length stays around 225 of a possible 300.

It also shows up as an inversion. Evaluating SB3 **without** its `VecNormalize` statistics —
i.e. deliberately degrading it as an optimiser — produced *lower* return and *higher* success:

| SB3 seed 3 | return | success |
|---|---|---|
| correctly evaluated | 113.6 | 25.5% |
| handicapped (no obs stats) | 40.6 | **88.5%** |

A worse optimiser completes the task more often, because it is worse at finding the loitering
exploit. That is about as direct a demonstration as one could ask for that the reward and the
task have come apart.

**Consequence for reading these results:** return is the right metric for judging *the
optimiser*, and the wrong metric for judging *the agent*. Both are reported above for that
reason. It is also why `figures/pointmaze_length.png` is worth more than it looks — length is
the one quantity both implementations log comparably.

`figures/pointmaze_success.png` makes the tension visible on our side, where per-episode
success is logged: the goal-reaching rate **dips below random** (to 0.16 around 130k steps)
while the agent is learning to sit near the goal, and only then climbs, reaching ~0.45 at 1M.
Return rises monotonically throughout. The two metrics genuinely disagree about whether the
first 300k steps were progress.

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

`figures/pointmaze_rollout.png` shows two successful episodes: the green ball reaches the red
goal in 26 and 33 steps respectively. Note these are the *good* episodes — the policy succeeds
about 42% of the time on that seed, exactly as §3 reports.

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
