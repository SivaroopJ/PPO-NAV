# Week 3 — Phase 3 addendum: was the degradation just the learning rate?

2026-08-24, git `e90b34d`. **Partly yes, and this corrects the Phase 3 headline.**

`PHASE3_BC_TO_PPO.md` section 5 named this as the test that had to be run before
its negative result could be trusted: the configs were tuned for training from
scratch (lr 3e-4, annealed), and fine-tuning a good policy normally uses a much
smaller step. Two lower rates were run, changing **nothing else** — same BC
checkpoints, same seeds, same 1M budget.

## 1. Result

500 episodes, greedy, 3 seeds. `start`/`end` are binned training success over the
first and last 2% of episodes.

| map | arm | per seed | mean | std | start → end | clearance |
|---|---|---|---|---|---|---|
| **Medium** | random init, lr 3e-4 | 0.272 / 0.432 / 0.496 | 0.400 | 0.094 | 0.12 → 0.37 | 0.104 |
| | BC init, lr 3e-4 | 0.814 / 0.864 / 0.874 | 0.851 | 0.026 | 0.99 → 0.88 | 0.104 |
| | BC init, **lr 3e-5** | 0.844 / 0.866 / 0.884 | **0.865** | 0.016 | 0.98 → 0.87 | 0.103 |
| | BC init, **lr 1e-5** | 0.808 / 0.836 / 0.850 | 0.831 | 0.017 | 0.98 → 0.88 | 0.104 |
| | **BC only, no PPO** | | **0.969** | 0.013 | — | 0.354 |
| **Large** | random init, lr 3e-4 | 0.254 / 0.260 / 0.630 | 0.381 | 0.176 | 0.09 → 0.42 | 0.103 |
| | BC init, lr 3e-4 | 0.362 / 0.476 / 0.524 | 0.454 | 0.068 | 0.92 → 0.43 | 0.104 |
| | BC init, **lr 3e-5** | 0.650 / 0.770 / 0.878 | **0.766** | 0.093 | 0.92 → 0.78 | 0.112 |
| | BC init, **lr 1e-5** | 0.598 / 0.722 / 0.966 | 0.762 | 0.153 | 0.93 → 0.78 | **0.171** |
| | **BC only, no PPO** | | **0.929** | 0.031 | — | 0.325 |

## 2. What this corrects

**On Large the learning rate was most of the story.** 0.454 → **0.766** for a 10x
smaller step, nothing else changed. Phase 3 reported that PPO "costs 40% of"
the BC policy on Large; at a fine-tuning-appropriate rate it costs **18%**. That
sentence was measured at one learning rate and stated too broadly, and the
corrected figure is the one to quote.

**On Medium the learning rate was not the story.** 0.851 → 0.865 → 0.831 across a
30x range is flat, and every arm remains ~0.10 below BC-only. Whatever costs
performance there is not step size.

**The core finding survives at every rate tested.** No arm, on either map, at any
learning rate, reaches BC-only. Every BC-initialised run still starts at 0.92–0.99
and ends lower. Lowering the rate reduces the damage; it does not remove it.

**One seed did beat BC-only.** Large, lr 1e-5, seed 3: **0.966** against BC-only's
0.929. So PPO *can* improve a BC policy here — but the same arm's other seeds gave
0.598 and 0.722 (std 0.153, the highest of any BC arm). *Interpretation:* the
upside exists and is not reliably reachable, which is the same bimodality Week 2
section 9 and Phase 0 section 4.3 kept finding.

**Gentler fine-tuning preserves clearance.** Large at lr 1e-5 holds 0.171 median
clearance against 0.103–0.112 for the faster arms — the only PPO arm all week that
retains a meaningful fraction of the demonstrator's clearance. The 0.103 contact
signature weakens exactly where the policy is least disturbed.

## 3. Honest status of the Phase 3 claim

| claim | status |
|---|---|
| "BC init massively improves PPO" | **holds** — 0.400 → 0.865 (Medium), 0.381 → 0.766 (Large) |
| "PPO degrades the BC policy" | **holds at every rate**, but the magnitude was overstated on Large |
| "on Large it costs 40%" | **corrected to 18%** at lr 3e-5 |
| "a bad critic is not the cause" | **holds** — value pretraining reached EV 0.92 and did not prevent it |
| "BC alone is the strongest method" | **holds in-distribution**, and see `MIXTURE_BC.md` for the out-of-distribution picture |

## 4. What is still untested

* **Even smaller rates / shorter fine-tunes.** The trend from 3e-4 → 3e-5 is large
  and 3e-5 → 1e-5 is flat, which suggests a floor near 0.77 on Large rather than
  monotone improvement — but only three rates were tried.
* **The inherited exploration std (~0.33)**, which Phase 3 listed as probe 2 and
  which has not been run. It is the natural explanation for the residual gap on
  Medium, where step size demonstrably is not.
* **KL-anchoring to the BC policy** remains the standard remedy and remains
  deliberately unimplemented: it adds a term to the PPO objective, which week 3
  section 2 forbids. Week 4 proposal.

## 5. Reproduction

```bash
python -m ppo.train --config configs/pointmaze_m_large.yaml --seed 1 \
  --exp_name ppo_bclr3e5_large --learning_rate 3.0e-5 \
  --init_from runs/bc__PointMaze_Large-v3__expert__1__*/model.pt
```

Config-only change. No PPO source modification of any kind; the diff against
`ppo/` remains 68 insertions, 0 deletions.
