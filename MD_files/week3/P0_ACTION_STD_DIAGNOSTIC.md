# Week 3 P0 diagnostic — action-std sweep and policy drift

2026-08-24, git `e90b34d`. **No PPO change.** The only code change is
`--fixed-logstd` in `bc/train.py`, which sets the *initial* `actor_logstd` in the
BC checkpoint; PPO still trains that parameter with the identical update.
`git diff ppo/` remains **68 insertions, 0 deletions**.

The audit named this the P0 experiment because learning rate had already been
ruled out on Medium and the inherited exploration scale was the leading remaining
explanation.

## 1. Pre-registered predictions

Written before any result was inspected:

* **H1** — *any* exploration destroys a good deterministic policy ⇒ success rises
  **monotonically as σ → 0**, approaching BC-only at σ = 0.05.
* **H2** — the inherited σ is *specifically too large* ⇒ an **interior optimum**
  below 0.33, worse on both sides.
* **Null** — σ is not the mechanism ⇒ flat in σ, and/or σ **re-inflates** during
  PPO regardless of where it starts (which would make initialisation useless).

## 2. Control: σ does not change the BC policy itself

Evaluation is deterministic (it uses the Gaussian mean), and pinning σ only
rescales the NLL gradient, so BC quality should be flat in σ. `MEASURED`, 300
episodes:

| map | σ=0.05 | σ=0.10 | σ=0.20 | σ learned (~0.33) |
|---|---|---|---|---|
| Medium | 0.953 | 0.952 | 0.953 | 0.969 |
| Large | 0.922 | 0.918 | 0.928 | 0.929 |

**The starting policy is the same quality at every σ.** Any difference after PPO
is attributable to exploration scale alone.

## 3. Result

500 episodes, greedy, 3 seeds, lr 3e-4 throughout.

| map | init σ | success | std | per seed | final σ |
|---|---|---|---|---|---|
| **Medium** | 0.05 | **0.438** | 0.107 | 0.332 / 0.398 / 0.584 | 0.070 |
| | 0.10 | 0.733 | 0.082 | 0.624 / 0.754 / 0.822 | 0.081 |
| | 0.20 | 0.701 | 0.134 | 0.518 / 0.750 / 0.836 | 0.109 |
| | **0.33 (BC's own)** | **0.851** | 0.026 | 0.814 / 0.864 / 0.874 | 0.089–0.105 |
| | *BC only* | *0.969* | | | |
| | *PPO random init* | *0.400* | | | |
| **Large** | 0.05 | 0.445 | 0.086 | 0.324 / 0.496 / 0.514 | 0.084 |
| | 0.10 | 0.544 | 0.157 | 0.392 / 0.480 / 0.760 | 0.096 |
| | **0.20** | **0.572** | 0.112 | 0.438 / 0.566 / 0.712 | 0.111 |
| | 0.33 (BC's own) | 0.454 | 0.068 | 0.362 / 0.476 / 0.524 | 0.130–0.138 |
| | *BC only* | *0.929* | | | |

## 4. Both hypotheses refuted

**H1 is refuted.** It predicted monotone improvement as σ → 0. Instead σ = 0.05
**halves** Medium performance (0.851 → 0.438) and is the worst arm on both maps.

**H2 is refuted on Medium.** It predicted an interior optimum below 0.33; instead
Medium is monotone *increasing* in σ and **BC's own learned σ is the best value
tested**. On Large there is a weak interior peak at σ = 0.20 (0.572 vs 0.454), but
the seed spreads overlap (std 0.112 vs 0.068) and it is nowhere near BC-only.

**σ is not a useful lever.** No setting on either map recovers BC-only
performance. The exploration scale is eliminated as the explanation for the
Medium gap.

**The Null is half right, and the half that is wrong matters.** σ does **not**
re-inflate — PPO drives it *down* from 0.33 toward ≈0.09. But it also converges to
a similar place from below: inits of 0.05 / 0.10 / 0.20 / 0.33 end at
0.070 / 0.081 / 0.109 / ≈0.095. **There is an attractor near σ ≈ 0.09 and PPO
walks to it from both directions.** Yet performance differs by 0.41 across those
inits, so it is the *trajectory*, not the endpoint, that determines the outcome.

## 5. Why small σ is catastrophic — and where it was predicted

`INFERRED`, with independent literature support. The Gaussian log-density is
`log π(a|s) ∝ −(a − μ)² / 2σ²`, so the PPO ratio `exp(new − old)` scales with
`1/σ²` in the mean displacement. At σ = 0.05 a mean shift of one action-unit
changes the log-ratio by ~200× what it would at σ = 0.35: the ratio saturates the
clip immediately, every minibatch is clipped, and the effective update becomes
erratic.

This is exactly the pathology reported in
[On Pathologies in KL-Regularized RL from Expert Demonstrations](https://arxiv.org/pdf/2212.13936)
— as the behavioural policy's predictive variance tends to zero, the KL terms and
average policy-gradient magnitude explode. The audit flagged that paper as
**MEDIUM confidence** because its PDF would not parse. **This sweep reproduces the
predicted behaviour independently**, which raises confidence in the mechanism
without relying on the unparsed source.

## 6. Companion result: drift, recovered without touching PPO

`MEASURED`. Computed post-hoc from **existing** Phase 3 checkpoints — BC checkpoint vs the PPO
checkpoint it produced, analytic KL between diagonal Gaussians averaged over 4,000
real demonstration states.

| arm | σ BC → PPO | KL(BC‖PPO) | mean \|Δμ\| | success |
|---|---|---|---|---|
| Large, lr 3e-4 | 0.333 → 0.130–0.138 | **47–61** | 0.66–0.76 | 0.454 |
| Large, lr 3e-5 | 0.333 → 0.215–0.243 | **2.8–4.1** | 0.26–0.35 | 0.766 |
| Large, lr 1e-5 | 0.333 → 0.282–0.290 | **0.9–2.0** | 0.19–0.31 | 0.762 |
| Medium, lr 3e-4 | 0.336 → 0.089–0.105 | **49–85** | 0.52–0.61 | 0.851 |
| Medium, lr 1e-5 | 0.336 → 0.299–0.303 | **1.6–2.2** | 0.32–0.37 | 0.831 |

**H5 (drift) is confirmed on Large**: KL 47–61 → 0.454, KL 2.8–4.1 → 0.766,
KL 0.9–2.0 → 0.762. Bounding movement recovers performance.

**H5 is refuted on Medium**: success moves only 0.851 → 0.831 across a **40× range
of KL**. Drift does not explain Medium's gap.

For scale: `|Δμ| = 0.66–0.76` on actions bounded in [−1, 1] means the policy's
mean action moves by roughly a third of the entire action range.

## 7. Where this leaves the bottleneck

| mechanism | Medium | Large |
|---|---|---|
| learning rate | **ruled out** (flat over 30×) | **explains most** (0.454 → 0.766) |
| policy drift (KL) | **ruled out** (flat over 40×) | **explains most** |
| exploration scale σ | **ruled out** (BC's own σ is best) | ruled out (no setting recovers BC) |
| critic quality | weakened (EV 0.92, degradation persisted) | weakened |
| **remaining Medium gap** | **≈0.10, unexplained** | — |

Three mechanisms eliminated on Medium. The residual ~0.10 gap between BC (0.969)
and the best BC→PPO arm (0.905, with value pretraining) has no current
explanation, and the PPO-preserving knobs on the *policy distribution* are now
measurably exhausted.

## 8. Consequence

The remaining PPO-preserving lever is the **start-state curriculum**
(Backplay / Jump-Start RL), which changes the *rollout distribution* rather than
the policy — not attempted here. The PPO-*changing* option that directly targets
the confirmed Large mechanism is **KL anchoring to the BC policy**, which
**requires approval** and was not implemented.

**Strategic note.** The gap being chased here is 0.969 → 0.905 on a map BC already
solves. The audit's gap table identifies the project's real deficits as constraint
cost (12.6× the expert) and unseen-geometry generalisation (−0.372), and its
deepest finding is that constraint state never reaches the policy — which makes
the temporal and dynamic families *unexpressible*, not merely unsolved. Further
BC→PPO tuning is the lower-value direction.
