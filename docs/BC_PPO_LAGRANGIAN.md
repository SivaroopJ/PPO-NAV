# Architecture B — `BC_PPO_LAGRANGIAN_SPARSE` (`PROPOSED_METHOD`)

**This is a research hypothesis. Do not assume it works.** Its performance is an
empirical question the experiments must settle.

## Motivation, from measured evidence

Week 3 established three things that motivate this architecture:

1. **BC solves the exploration problem.** BC from the geometric planner scores
   0.969 / 0.929 on Medium / Large with *zero environment interaction*, against
   1M-step vanilla PPO's 0.400 / 0.381.
2. **BC does not solve constraint satisfaction.** It pays **15.57** cost on
   all-walls against the expert's **0.628** — 25×.
3. **A fixed reward penalty cannot fix that.** Week 2 swept penalty magnitude
   across 50× (0 of 5 arms passed) and penalty *shape* (also failed).

So the two failures are separable, and each has a candidate fix: **BC for
exploration, a Lagrangian for the constraint.** That is the hypothesis.

## Architecture

```
geometric planner → demonstrations → BC → actor + task critic
                                              ↓
                          PPO-Lagrangian (fresh cost critic, λ)
                                              ↓
                                 sparse-reward constrained policy
```

## PPO-Lagrangian formulation

**Reference:** Ray, Achiam & Amodei (2019), *Benchmarking Safe Exploration in
Deep Reinforcement Learning* (`openai/safety-starter-agents`); the same
formulation is implemented in OmniSafe.

**Combined advantage.**

```
A = (A_reward − λ · A_cost) / (1 + λ)
```

* The cost advantage is **subtracted**, so a transition that raises expected cost
  is made less likely. `test_cost_advantage_is_subtracted_not_added` pins the sign.
* The `(1 + λ)` division is in the reference and is **not cosmetic**: without it
  the effective policy step size grows with λ, so the run destabilises exactly
  when the constraint starts to bind.
* **At λ = 0 this reduces to vanilla PPO's objective exactly**, which is what
  makes the two algorithms comparable at initialisation.
  `test_combined_advantage_reduces_to_vanilla_ppo_at_lambda_zero` pins it.

**Dual ascent**, once per iteration, driven by the *measured episodic* cost:

```
λ ← clip( λ + lr_λ · (J_C − d),  0,  λ_max )
```

`J_C` is the mean episodic cost over episodes finished in the iteration; `d` is
`cost_limit`. Episodic rather than per-step because the budget is an
episode-level quantity. λ is projected to `[0, λ_max]`: unbounded λ swamps the
task advantage and collapses the policy to "never move".

**Cost advantages** are estimated by a second GAE pass over the cost signal,
using **the same `ppo.buffer.compute_gae`** via a second `RolloutBuffer` — so the
estimator is the one already unit-tested in `tests/test_gae.py`, not a new one.

**Cost critic** is a third separate trunk, matching the project's convention that
actor and critic do not share. It is trained by MSE on discounted cost returns
with weight `cost_vf_coef`.

## BC initialisation — and what is deliberately NOT initialised

`load_bc()` loads the BC checkpoint into the actor and task critic with
`strict=True`. **The cost critic is left fresh.** A BC checkpoint contains no
information about the value of future constraint cost; initialising it from the
reward critic would assert an equivalence that does not hold. Section 10 of the
brief asks for exactly this, and
`test_bc_checkpoint_loads_into_the_actor_and_leaves_the_cost_critic_fresh`
pins it.

Observation statistics transfer with the weights, because on a `normalize_obs`
env they are part of the policy.

## Task reward and cost stay separate

`info["cost"]` is **never** folded into `reward` — verified across
`ContinuousConstraintWrapper`, `EpisodeCostWrapper`, and the training loop.
The experiment config sets `cconstraint.shape: cost_only`, which switches the
reward penalty **off** entirely, so *all* constraint pressure comes from λ.
Leaving the penalty on would mean the penalty and λ were both pushing and no
effect could be attributed to either.
`test_env_keeps_task_reward_and_cost_separate` asserts the reward stays in
`{0, 1}` even on violating steps.

## Preservation of vanilla PPO

`ppo_lag/` is a **separate package**. It imports `ppo.core.ActorCritic`,
`ppo.buffer.RolloutBuffer` and `ppo.utils`, and **never imports or modifies
`ppo/train.py`**. `test_ppo_lag_does_not_import_or_shadow_ppo_train` enforces
that mechanically. `git diff ppo/` is unaffected by this package: 68 insertions,
0 deletions, 0 modified lines — all from the earlier `init_from` work.

## Hyperparameters

| | default | note |
|---|---|---|
| `cost_limit` (d) | 1.0 | episodic cost budget |
| `lambda_lr` | 0.035 | dual step size |
| `lambda_init` | 0.0 | first updates are pure PPO, so early degradation is attributable to PPO not to λ |
| `lambda_max` | 100.0 | projection ceiling |
| `cost_gamma` / `cost_gae_lambda` | 0.99 / 0.95 | kept separate from the task discount |
| `cost_vf_coef` | 0.5 | |
| `normalize_lagrangian` | true | the `(1+λ)` division |

## Logging

`lagrangian.csv` per run: λ, episodic cost, cost limit, cost value loss, task and
cost advantage mean/std, cost explained variance, policy entropy, approx KL.
The standard PPO scalars go through the shared `Logger`, so `updates.csv` has the
same columns as a vanilla-PPO run and the two are directly comparable.
**λ dynamics are never hidden.**

## Implementation defect found and fixed (2026-08-24)

The first three B5 runs were **invalid** and were deleted. `ppo_lag/train.py`
built its two `RolloutBuffer`s from a shared kwargs dict that omitted
`action_dtype`, so both fell back to the constructor default `torch.long`.
PointMaze actions live in `[-1, 1]`, so every stored action was truncated
toward zero — mostly to exactly `0`. The stored log-prob still described the
real sampled action, so `exp(new_logp - old_logp)` was not 1 at initialisation
and the PPO ratio was meaningless from the first minibatch onward.

This is trap #1 in CLAUDE.md's "Continuous actions" section, reached by a
different route: not `actions.reshape(-1)`, but a `**kwargs` dict that silently
dropped the argument. Vanilla `ppo/train.py:76` passes it correctly, so only
`ppo_lag` was affected.

Measured, first minibatch of the first epoch, before any gradient step:

| | ratio mean | ratio range | approx_kl, iteration 1 | entropy after 8 iters |
|---|---|---|---|---|
| before | 2.573 | 0.0002 – 62.70 | ~5.7 | collapsing |
| **after** | **1.000000** | **0.999997 – 1.000004** | **0.0296** | stable ~0.52 |

The visible symptom was a runaway: episodic cost rose 10 → 270 (the agent
stopped reaching the goal, so episodes ran the full 300 steps inside forbidden
regions), which drove λ to its `lambda_max` ceiling within ~25 iterations. That
looked exactly like a mis-tuned dual step size, and a λ sweep was launched to
chase it. The sweep was the wrong diagnosis: capping `lambda_max` at 1.0 did not
help, and the decisive test was freezing **λ = 0**, where the objective is
*identical* to vanilla PPO and `approx_kl` was still ~5 where vanilla PPO gives
~0.01 on the same environment. That localised the fault to the update loop
rather than the Lagrangian.

**Why 16 tests did not catch it.** Every existing test re-derived a *formula*
(`(A_r - λ A_c)/(1+λ)` at λ=0, the sign of the cost term, the projection
bounds). None executed the training loop. Two tests were added and
mutation-verified — reverting the one-line fix turns
`test_ratio_is_exactly_one_before_any_gradient_step` red (ratio mean 1.424) and
restoring it turns it green:

* `test_lagrangian_buffer_does_not_truncate_continuous_actions` — unit level,
  and it also asserts that a `torch.long` buffer *does* truncate, so the guard
  cannot quietly become vacuous.
* `test_ratio_is_exactly_one_before_any_gradient_step` — end to end on Pendulum
  (continuous, no MuJoCo), marked `slow`.

The `slow` marker is now registered in `pyproject.toml`; it previously was not.

## Results

See `WEEK3_CONTINUOUS_NAVIGATION_RESULTS.md` §6–7.
