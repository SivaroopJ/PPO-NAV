# Week 3 — Phase 3: BC → unchanged PPO

2026-08-24, git `e90b34d`. **424 tests pass.**
Figure: `figures/phase3_bc_to_ppo.png`.

Section 29 Phase 3 and section 22 Baselines 1/2/3. Everything after
initialisation is identical: same config file, same seeds, same 1M step budget,
same evaluation. The random-init arm is the Phase 0 sweep, reused unchanged
rather than re-run, which is what makes "everything else identical" literally
true rather than approximately.

## 1. The PPO-side change: 68 insertions, 0 deletions

```
ppo/config.py | 12 ++++++++++++    one field: init_from
ppo/train.py  |  7 +++++++         two functional lines
ppo/utils.py  | 49 +++++++++++++++ one function: load_init_checkpoint
3 files changed, 68 insertions(+)
```

**No existing PPO line was modified or removed.** The update mathematics — loss,
clipped surrogate, GAE, advantages, returns, schedule, minibatching — is
untouched. `init_from` defaults to `""`, so the default path is byte-identical to
before the field existed.
`tests/test_ppo_init_from.py::test_ppo_diff_is_purely_additive` enforces this
mechanically by parsing `git diff` and failing on any removed line, which is the
section 35 guard.

`load_init_checkpoint` restores two things. Weights, with **`strict=True`** — a
partial load would start PPO from a half-random policy while the run reported it
started from BC. And **`obs_rms`**, because on a `normalize_obs` env the
observation statistics are part of the policy: BC's come from its demonstration
set, a fresh PPO env starts at zero-mean/unit-variance, and without the transfer
the pretrained network is fed a completely different input scale for the first
several thousand steps. The loader raises rather than proceeding if a checkpoint
lacks them.

## 2. Result — and it is a negative one

500 episodes, greedy, 3 seeds.

| map | arm | per seed | mean | std | min |
|---|---|---|---|---|---|
| **Medium** | random init | 0.432 / 0.272 / 0.496 | 0.400 | 0.094 | 0.272 |
| | BC init | 0.814 / 0.874 / 0.864 | **0.851** | 0.026 | 0.814 |
| | BC + value init | 0.946 / 0.848 / 0.920 | **0.905** | 0.041 | 0.848 |
| | **BC only, no PPO** | 0.954 / 0.966 / 0.986 | **0.969** | **0.013** | **0.954** |
| | planner | — | 1.000 | — | — |
| **Large** | random init | 0.254 / 0.260 / 0.630 | 0.381 | 0.176 | 0.254 |
| | BC init | 0.524 / 0.476 / 0.362 | **0.454** | 0.068 | 0.362 |
| | BC + value init | 0.780 / 0.488 / 0.404 | **0.557** | 0.161 | 0.404 |
| | **BC only, no PPO** | 0.886 / 0.942 / 0.958 | **0.929** | **0.031** | **0.886** |
| | planner | — | 1.000 | — | — |

**Against the PPO baseline, BC initialisation is a large win**: 0.400 → 0.905 on
Medium, 0.381 → 0.557 on Large.

**Against BC alone, every PPO arm is worse.** 0.969 → 0.905 on Medium; 0.929 →
0.557 on Large. Running unchanged PPO on a BC policy *costs* performance.

> **CORRECTION (see `PHASE3_LR_ADDENDUM.md`).** The Large figure here was measured
> at lr 3e-4, the rate tuned for training from scratch. At a fine-tuning-
> appropriate lr 3e-5 the same arm reaches **0.766**, so the cost on Large is
> **18%, not the 40% this section originally claimed**. The direction of the
> finding survives at every rate tested — no arm on either map reaches BC-only,
> and every BC-initialised run still starts near 0.92–0.99 and ends lower — but
> the magnitude was overstated and 0.766 is the number to quote.

## 3. The mechanism: monotone degradation from the first update

PPO does not fail to improve the BC policy. It actively degrades it, immediately
and monotonically. Binned training success at the start, middle and end of each
run:

| run | start | mid | end | episodes | EV early | EV late |
|---|---|---|---|---|---|---|
| BC init, Large s1 | 0.96 | 0.77 | 0.58 | 2,622 | 0.685 | 0.917 |
| BC init, Large s2 | 0.90 | 0.55 | 0.38 | 2,127 | 0.640 | 0.789 |
| BC init, Large s3 | 0.90 | 0.42 | 0.33 | 2,024 | 0.670 | 0.855 |
| BC init, Medium s1 | 0.99 | 0.85 | 0.83 | 5,984 | 0.745 | 0.962 |
| BC init, Medium s2 | 0.97 | 0.93 | 0.90 | 7,666 | 0.686 | 0.971 |
| BC+value, Large s1 | 0.95 | 0.73 | 0.73 | 2,780 | **0.920** | 0.956 |
| BC+value, Large s3 | 0.90 | 0.57 | 0.43 | 2,137 | **0.909** | 0.905 |
| BC+value, Medium s3 | 0.99 | 0.91 | 0.93 | 7,621 | **0.921** | 0.969 |

Every arm on every seed starts near the BC policy and falls. None recovers.

**The critic is not the explanation, though it is part of it.** Value pretraining
does what it was added to do — early explained variance rises from ~0.68 to
~0.92 — and it does reduce the damage (Large 0.454 → 0.557, Medium 0.851 →
0.905). But degradation still happens with a critic explaining 92% of return
variance from the first update, so a bad value function is not the cause.

**The Large panel of the figure is the sharpest evidence.** BC-init falls from
0.93 while random-init climbs from 0.11, and the two very nearly meet around
0.45–0.55. *Interpretation, not measured:* PPO under this reward and these
hyperparameters has an attractor near 0.5 on Large and pulls the policy there
regardless of where it starts. On Medium the pull is real but much weaker — the
BC arms end at 0.85–0.91 against random init's 0.40 — so initialisation still
matters there.

**Hypothesis for why, with the evidence that suggests it:** under sparse reward
the learning signal comes only from episodes that reach the goal, and the
inherited Gaussian std of ~0.33 injects exploration noise into every action. On a
long-horizon map that noise has more steps to compound, so more rollouts fail,
and the advantage estimate is dominated by which noise happened to succeed rather
than by anything about the policy. The episode counts support this: Large yields
2,024–2,780 episodes per 1M steps against Medium's 5,551–7,709, so the harder map
gets roughly a third as many learning signals *and* suffers more noise
accumulation per episode. This is a hypothesis; section 6 lists what would test it.

**Clearance regresses too.** BC handed PPO a policy at 0.325–0.354 median
clearance with 16–23% wall-hugging; after PPO the BC-init arms sit at 0.104 with
58–67% hugging — back toward the wall-contact signature of Phase 0's unsolved
policies. Value pretraining partially resists this on Medium (0.218 clearance,
41% hugging). Whatever PPO is optimising toward, it walks the policy back onto
the walls.

## 4. Answers to the section 32 questions this phase can address

**Q1 — does BC initialisation improve PPO convergence?** **Yes, decisively.** From
the first update the BC arms are far above random init, and on Medium they never
fall to it. But "improves PPO" is not the same as "improves the result".

**Q2 — does BC improve final success?** **Against PPO, yes. Against BC alone,
no.** The best PPO arm is worse than doing no PPO at all on both maps.

**Q3 — does BC reduce seed variance?** **Yes.** Medium std 0.094 → 0.026 (BC
init); Large 0.176 → 0.068. Note the exception: BC+value on Large has std 0.161,
because seed 1 held 0.780 while seeds 2 and 3 fell to ~0.45 — the degradation is
itself seed-dependent.

**Q13 — does it reduce the seed-dependent basins of Week 2?** Partially. The
spread narrows, but on Large the basin reappears inside the BC+value arm.

## 5. What this does not show

* This is **one hyperparameter setting**. The configs were tuned for training from
  scratch (lr 3e-4 with annealing, 10 epochs × 32 minibatches per iteration).
  Fine-tuning a good policy is a different problem and would normally use a much
  smaller step. **The result is "PPO as configured degrades BC", not "PPO cannot
  benefit from BC".**
* Only **two maps and 1M steps**. It is possible the arms cross given far longer.
  Nothing here rules that out.
* The BC-only policy has never been exposed to its own state distribution, so its
  0.969/0.929 could still be fragile in ways a 500-episode evaluation on the
  training geometry does not reveal. Section 19's generalisation split is the test
  for that and has not been run yet.

## 6. What to do next, in the order I would do it

1. **Lower the fine-tuning learning rate** (1e-5 to 3e-5) and re-run BC init. This
   is the single most likely explanation and it is a config change, not a code
   change — no PPO modification of any kind. It should be done before any
   conclusion about BC → PPO is treated as settled.
2. **Reduce the inherited exploration std.** BC learns ~0.33; a fine-tune at
   0.1 tests the noise-accumulation hypothesis directly. Also config-only.
3. **Run the generalisation split (section 19)** on the BC-only policies. If BC
   holds up on unseen geometry, then "BC alone is the strongest method here" is a
   real result rather than an artifact of evaluating on training layouts.
4. **KL-anchoring to the BC policy** is the standard remedy and is deliberately
   NOT done: it adds a term to the PPO objective, which Week 3 section 2 forbids.
   Recorded as a Week 4 proposal, per the brief's instruction to document rather
   than implement such ideas.

The honest headline for the week so far: **demonstration data is worth far more
than environment interaction on these maps, and unchanged PPO cannot currently
exploit a good initialisation without damaging it.**
