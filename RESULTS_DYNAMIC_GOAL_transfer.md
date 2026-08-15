# Transfer matrix: optimality_ratio against `env.goal_move_every`

300 episodes, greedy, seed 0; mean over 1 training seeds.

| trained on \ evaluated at | 0 | 3 | 2 | 1 |
|---|---|---|---|---|
| `ppo_dg_rw_k1` | +0.4944 | +0.9810 | +0.9795 | +0.9785 |
| `ppo_dg_rw_k2` | +1.0000 | +0.9984 | +0.9977 | +0.3107 |
| `ppo_dg_rw_k3` | +1.0000 | +0.9984 | +0.9977 | +0.3107 |
| `ppo_dg_static` | +1.0000 | +0.9984 | +0.9977 | +0.3107 |
