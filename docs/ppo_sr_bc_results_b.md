# Section B — obstacle-aware observation: does it generalise to unseen mazes?

Branch `PPO_SR_BC`. Track A (same observation, hand-built mazes) is in
`docs/ppo_sr_bc_results.md`; implementation notes in `docs/ppo_sr_bc.md`.

> **These numbers are NOT comparable with Track A's.** The policy here sees 24 floats —
> the 8-float Track A prefix plus 16 wall-range rays — so it can perceive obstacles and
> Track A's cannot. Different information, different question. Checkpoints do not cross
> the boundary: the input widths differ and `load_state_dict(strict=True)` refuses.

**Question.** *Can BC + PPO-SR learn transferable obstacle avoidance when the policy is
explicitly given local constraint information?*

**Protocol.** 30 generated mazes, split **20 train / 5 val / 5 test by map**. All RL arms
train on the 20 training maps *simultaneously* (40 sub-envs, 20 sibling pairs, one map per
pair) for 3M steps, 3 seeds. Everything below is **500 greedy episodes on each of the 5
maps no policy ever trained on**, evaluation seed 0. BC model selection used the *val*
split at seed 7; demonstration seeds start at 100000. Nothing reported here was tuned on.

---

## 1. The main table — 5 unseen maps

| Method | n | Success | Collision (step) | Collision (ep) | Min clearance | Path len | Steps | Env steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO + obs (scratch) | 3 | 0.669 ± 0.036 | 0.404 ± 0.024 | 0.910 ± 0.029 | 0.095 ± 0.006 | 5.64 | 203 | 3M |
| **PPO-SR + obs (scratch)** | 3 | 0.718 ± 0.049 | 0.360 ± 0.009 | 0.956 ± 0.042 | 0.078 ± 0.013 | 10.18 | 228 | 3M |
| BC → PPO + obs | 3 | 0.660 ± 0.019 | 0.056 ± 0.009 | 0.601 ± 0.035 | 0.163 ± 0.007 | 9.23 | 243 | 3M |
| **BC → PPO-SR + obs** | 3 | 0.585 ± 0.044 | 0.085 ± 0.014 | 0.711 ± 0.064 | 0.138 ± 0.014 | 9.53 | 251 | 3M |
| **BC only (24-d)** | 1 | 0.625 | 0.038 | 0.630 | 0.163 | 9.48 | 256 | **0** |
| BC only (8-d ablation) | 1 | 0.500 | 0.265 | 0.912 | 0.087 | 10.50 | 296 | 0 |
| BC 8-d, 1 map — a *Track A* policy | 1 | 0.149 | 0.419 | 0.981 | 0.072 | 12.10 | 358 | 0 |

Expert (the planner) is **1.000 success / 0.000 collision** on every one of these maps,
with mean minimum clearance 0.295. That is the ceiling, and it reads the maze geometry
directly — it is a controller, not a policy.

### By difficulty tier

| Method | n | easy | medium | hard | all |
|---|---:|---:|---:|---:|---:|
| PPO + obs (scratch) | 3 | 0.526 | 0.780 | 0.680 | 0.669 |
| PPO-SR + obs (scratch) | 3 | 0.539 | 0.845 | 0.736 | 0.718 |
| BC -> PPO + obs | 3 | 0.655 | 0.767 | 0.627 | 0.660 |
| **BC -> PPO-SR + obs** | 3 | 0.563 | 0.760 | 0.533 | 0.585 |
| BC 24-d (0 env steps) | 1 | 0.584 | 0.746 | 0.598 | 0.625 |
| BC 8-d ablation | 1 | 0.416 | 0.594 | 0.497 | 0.500 |
| BC 8-d, 1 map (Track A policy) | 1 | 0.000 | 0.227 | 0.173 | 0.149 |

---

## 2. What the observation buys, isolated

Track B changes **two** things against Track A: the observation gains 16 ray channels, and
training moves from one map to twenty. A good Track B number cannot be attributed to either
without holding one fixed. `bc.train --drop-lidar` truncates the **same** datasets back to
8 floats, so maps, pairs, seeds, demonstrator and every recorded action are held exactly
constant and the only difference is what the policy may see. (Safe because the lidar wrapper
*appends*: `obs[0:8]` is byte-identical either way.)

| BC arm | obs | maps | Success | Collision (step) | Min clearance |
|---|---|---:|---:|---:|---:|
| Track A policy | 8-d | 1 | 0.149 | 0.419 | 0.072 |
| ablation | 8-d | **20** | 0.500 | 0.265 | 0.087 |
| Track B | **24-d** | 20 | **0.625** | **0.038** | **0.163** |

Decomposed:

| step | Δ success | Δ collision/step | Δ min clearance |
|---|---:|---:|---:|
| adding **19 maps** | **+0.351** | −37% | +21% |
| adding **16 rays** | +0.125 | **−86%** | **+87%** |

> **Map diversity buys goal-reaching; the ray channel buys safety.**

Neither alone explains the result. Reporting only Track A vs Track B would have let either
be credited with the whole effect. Note also that this **contradicts a prior from week 3**,
which measured a constraint channel making things *worse* in three of four arms — that
finding holds on a *fixed* map, where the channel is redundant with position. Across varying
geometry the sign reverses, decisively.

## 3. The ablation this track was built for: F2 vs F5

*Does BC add anything once the policy can already see obstacles?*

| | PPO-SR + obs, scratch | BC → PPO-SR + obs |
|---|---:|---:|
| Success | **0.718 ± 0.049** | 0.585 ± 0.044 |
| Collision (step) | 0.360 ± 0.009 | **0.085 ± 0.014** |
| Collision (episode) | 0.956 | **0.711** |
| Min clearance | 0.078 | **0.138** |

**It is a trade, not a win.** BC initialisation cuts collision-steps **4.2×** and nearly
doubles clearance, and costs **0.133 success**. The answer to "does BC help" is therefore
*"it depends which of the two metrics the application cares about"* — which is the honest
answer and not the one the hypothesis predicted.

The pattern is consistent across every arm and is the single most robust thing in this
table: **every BC-initialised arm sits at 0.038–0.085 collision/step; every from-scratch arm
sits at 0.360–0.404.** A 5–10× separation that 3M steps of online RL does not erase. The
demonstrations teach a wide-berth route and fine-tuning does not unlearn it.

## 4. Does Sibling Rivalry still contribute? Its sign flips.

| | PPO | PPO-SR | Δ |
|---|---:|---:|---:|
| from scratch | 0.669 | **0.718** | **+0.049** |
| after BC | **0.660** | 0.585 | **−0.075** |

From scratch SR helps, as it did throughout Track A. After BC initialisation it *hurts*.

A tempting explanation is that SR degenerates at BC init: sibling separation ρ collapses to
0.046 and `accept_rate_c` pins near 1.0, so Algorithm 1's filter stops binding and the SR
reward `min(0, −d(s_T,g) + d(s_T,ḡ))` → 0 when siblings coincide. **That explanation does
not survive checking**, and it is recorded here because it was nearly reported as a finding:

| arm | accept_c early → late | ρ early → late | final success |
|---|---|---|---:|
| A: `sr_hard_sr` | 0.573 → 0.969 | 2.03 → 0.27 | 0.784 |
| A: `sr_medium_sr` | 0.625 → 1.000 | 1.81 → 0.13 | 0.994 |
| B: `obs_sr` | 0.663 → 0.917 | 1.65 → 0.53 | 0.628 |

Track A's SR arms — which produced a **0.74** success gap over PPO on `hard` — end at
accept rates of 0.969–1.000, *higher* than Track B's. A rising accept rate is simply what
happens as a policy converges and its siblings stop diverging; it is not a miscalibration.
Recalibration would also push the wrong way: fresh-policy median ρ on this bank is **3.02**,
so a measured ε would be *larger* than the 2.25 used, making the filter more permissive still.

So SR's reversal is **measured and unexplained**. It is not an artifact of ε.

## 5. Sample efficiency, and an uncomfortable comparison

**BC alone, with zero environment steps, is within 0.093 of the best RL arm and has the
lowest collision rate of anything measured** (0.038 vs 0.360 for the best RL arm's).

| | Success | Collision (step) | Env steps |
|---|---:|---:|---:|
| BC only | 0.625 | **0.038** | **0** |
| best RL (PPO-SR scratch) | **0.718** | 0.360 | 3M × 3 seeds |

3M environment steps per seed buys **+0.093 success and 9.5× the collision rate**. On the
hard tier BC-only (0.598) is ahead of BC→PPO-SR (0.533) outright.

The cost side: 4,000 planner episodes over 20 maps (~458k transitions, minutes of CPU) and
~8 minutes of cloning, against ~78 minutes per RL run.

## 6. What this does not show

* **The ceiling is far away.** The planner is 1.000/0.000 on these maps; the best learned
  policy is 0.718 with a 0.36 collision rate, or 0.625 with 0.038. Nothing here is close to
  solving the task — the claim is about *relative* effects, not absolute competence.
* **Three seeds**, and the seed spread (±0.02 to ±0.05) is comparable to some of the effects
  being discussed. The F2-vs-F5 gap (0.133) is ~3× the pooled spread; the SR reversal
  (0.049 and −0.075) is closer to it and should be treated as weaker evidence.
* **One BC checkpoint**, not three. BC seed variance is unmeasured in Track B, so every BC
  and BC-initialised row inherits an unquantified source of variation.
* **The `frame: world` lidar was not ablated against `frame: goal`.** A goal-relative ray
  frame is the more transferable choice in principle and is implemented but untested.
* **`accept_rate_c` near 1.0 late in training is normal here, not evidence of anything** —
  see §4. It is stated because the opposite reading is intuitive and wrong.

## 7. Answering the brief's Track B question

> *Does obstacle-aware BC → PPO-SR generalise better than PPO-SR trained from scratch?*

**On safety, yes and by a large margin: 4.2× fewer collision-steps and nearly double the
clearance, on maps never seen. On success, no: it is 0.133 worse.** And the component
responsible for the safety half is the *observation*, not BC — BC's contribution is to
preserve a cautious route that online RL would otherwise trade away for reward.
