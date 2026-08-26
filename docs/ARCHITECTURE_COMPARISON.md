# Architecture comparison

How the arms relate, what each is for, and what is legitimately comparable.

## The arms

| id | arm | label | reward | constraint handling | trained on |
|---|---|---|---|---|---|
| B0 | random policy | baseline | — | — | — |
| B1 | vanilla PPO | baseline | sparse | reward penalty | 1M env steps |
| B2 | BC | baseline | — (imitation) | inherited from planner | 0 env steps |
| B3 | BC → vanilla PPO | baseline | sparse | reward penalty | 1M env steps |
| **B4** | **SAC + HER** | **`KNOWN_DENSE_REWARD_REPRODUCTION`** | **dense** | — | 150k env steps |
| **B5** | **BC → PPO-Lagrangian** | **`PROPOSED_METHOD`** | **sparse** | **λ on separated cost** | 1M env steps |
| — | geometric planner | oracle | — | by construction | n/a |

## What is and is not comparable

**B4 is not a target B5 must beat.** They solve different problems: B4 has dense
reward and no constraint; B5 has sparse reward and a constraint. B4's role is a
**ceiling for the dense setting** and a check that the environment is
implemented correctly. Reading "B4 > B5" as "the reproduction beat our method"
would be the central interpretation error, and it is why the two carry different
labels in code and documentation.

**The planner is not an RL result.** It reads the maze layout and the forbidden
boxes and runs Dijkstra. It is an upper bound *for our current maps*, and its
0.000 cost is a safety-filter result, not something an RL policy should be
expected to match.

**B1/B2/B3/B5 are directly comparable**: same maps, same sparse reward, same
start/goal distribution, same horizon, same 500-episode greedy evaluation through
`scripts/eval.py`, same seeds.

## The questions each comparison answers

| comparison | question |
|---|---|
| B4 vs B1 | how much does **dense reward** help? |
| B2 vs B1 | how much does **BC** help? |
| B3 vs B2 | does **PPO refinement** add anything on top of BC? |
| B5 vs B3 | does the **Lagrangian** improve constraint satisfaction? |
| B5 vs B5-ablation (random init) | does **BC** solve the exploration problem for the Lagrangian? |

## What is already established

`MEASURED`, and it decomposes the problem cleanly:

* **BC solves exploration.** 0.969 / 0.929 on Medium / Large with *zero*
  environment interaction, against vanilla PPO's 0.400 / 0.381.
* **BC does not solve constraint satisfaction.** 15.57 cost on all-walls against
  the expert's 0.628.
* **PPO refinement subtracts.** Every BC → PPO arm, at every learning rate and
  every exploration scale tried, ends below BC alone.
* **Constraint observability fixes navigation, not cost.** Making the region
  visible to vanilla PPO moved wedge success 0.245 → **0.687** (2.8×) while cost
  stayed flat (0.915 → 0.937). On all-walls, where PPO already worked, it was
  mildly harmful (0.855 → 0.733).

That last result is why the Lagrangian is worth testing rather than assumed
redundant: **nothing tried so far moves constraint cost.** A fixed reward penalty
failed across 50× of magnitude and across five shapes (Week 2); demonstrations
failed (Phase 4); observability failed (above). λ is the remaining mechanism that
targets cost directly.

## Preservation of the baseline

`ppo_lag/` is a separate package that imports `ppo.core`, `ppo.buffer` and
`ppo.utils` but **never** `ppo.train`
(`test_ppo_lag_does_not_import_or_shadow_ppo_train`). `git diff ppo/` is
68 insertions, 0 deletions, **0 modified lines** — entirely from the earlier
`init_from` field. Every arm above remains independently runnable.

## Results

`WEEK3_CONTINUOUS_NAVIGATION_RESULTS.md`.
