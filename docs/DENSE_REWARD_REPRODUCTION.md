# Architecture A — `KNOWN_DENSE_REWARD_REPRODUCTION`

**This is a reproduction, not our contribution.** Its purpose is to verify the
continuous navigation environment is correctly implemented, reproduce a known
strong solution, and establish what dense reward achieves — so the sparse-reward
result has a ceiling to be read against.

## Reference method

**Soft Actor-Critic + Hindsight Experience Replay.**

| | |
|---|---|
| SAC | Haarnoja et al. 2018, *Soft Actor-Critic* |
| HER | Andrychowicz et al. 2017, *Hindsight Experience Replay* |
| Implementation | `stable-baselines3` 2.9.0 — `SAC` + `HerReplayBuffer` (official) |

**Why this method rather than another.** PointMaze is a goal-conditioned
continuous-control task whose observation is a Dict of
`(observation, achieved_goal, desired_goal)`. That is exactly the interface HER
was designed for, and SAC+HER is the reference off-policy solution for these
maze environments. Section 3 of the brief asks not to approximate a method when
an official implementation exists — SB3's is official and is used unmodified.

Rejected alternatives: PPO-based dense baselines (we already have vanilla PPO, so
it would not be an independent reference); OGBench's offline methods (offline, not
a dense-reward online solution); CBF/planner methods (privileged geometry — that
is our planner, a different category).

## Exact specification

| | |
|---|---|
| Observation | Dict `(observation(4), achieved_goal(2), desired_goal(2))`, SB3 `MultiInputPolicy` |
| Action | `Box(-1, 1, (2,))` — force, `gear=100`, 100 Hz (`frame_skip=1`, `timestep=0.01`) |
| **Reward** | **dense, taken verbatim from the environment**: `exp(-‖achieved − desired‖)`, `maze_v4.py:375-382`, i.e. the `PointMaze_*Dense-v3` registrations |
| Network | SB3 default `MultiInputPolicy` |
| HER | `n_sampled_goal=4`, `goal_selection_strategy="future"` (the strategy the HER paper reports best) |
| Success | ‖achieved − desired‖ ≤ **0.45** — the environment's own threshold (`maze_v4.py:382`; note the class docstring says 0.5 and is wrong) |
| Evaluation | the project's `scripts/eval.py` conventions, so the number is comparable with every other arm |

**No reward of our own is invented.** The dense reward is the environment's.

## Documented deviations

1. **`continuing_task=True` for the dense arm.** This is the one substantive
   deviation and it is deliberate. `MD_files/week2/RESULTS_POINTMAZE.md` §4
   measured that dense reward with `continuing_task=False` makes return a
   *perverse* objective — reaching the goal ends the episode and forfeits the
   remaining reward, so both our agent and the SB3 oracle learned to **loiter
   beside the goal rather than enter it**. `continuing_task=True` is the setting
   under which the dense reward is a sane objective and is what the D4RL/Minari
   maze datasets use. Running the dense arm the other way would reproduce a
   known artifact rather than the method.
2. **Hyperparameters are SB3 defaults** except those tabulated above. We have no
   published SAC+HER hyperparameter table for these exact maps, so no tuning was
   performed rather than tuning silently.
3. **150k steps, 3 seeds** — a compute budget, not a reproduction of any
   published training length.

## Reproduction

```bash
python scripts/train_sac_her.py --env-id PointMaze_MediumDense-v3 --seed 1 \
  --total-timesteps 150000
```

Every run writes `method.json` recording the label, references, reward
definition, deviation, and hyperparameters.

## Results

See `WEEK3_CONTINUOUS_NAVIGATION_RESULTS.md` §2. **This architecture's number is
a ceiling for the dense setting, not a target our sparse method must beat** — the
two solve different problems, and conflating them is the main interpretation
error this document exists to prevent.
