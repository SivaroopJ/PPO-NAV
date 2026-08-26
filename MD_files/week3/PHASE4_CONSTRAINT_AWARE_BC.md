# Week 3 — Phase 4: successful + violating data

2026-08-24, git `e90b34d`. Sections 8 and 29 Phase 4; questions **Q4** and **Q5**.

Phase 2 measured the failure this phase exists to fix: BC clones success but not
constraint satisfaction, paying **22x the expert's cost on all-walls** while
imitating that expert's own trajectories. Three arms, 3 seeds, 500 episodes.

| arm | imitation loss trained on | violations used how |
|---|---|---|
| **A** positive-only BC | Dataset A | not at all |
| **B** + auxiliary safety head | Dataset A | shape the shared trunk via P(safe｜s,a) |
| **C** naive BC on all data | A **and** B | imitated directly — what section 8 warns against |

Arm B is section 10 Option 1: the head reads the actor trunk's penultimate
features (`agent.actor[:4]`), so its gradient shapes the representation the policy
uses, and it is **discarded before the checkpoint is written** — the saved
`state_dict` is a plain `ActorCritic` and the Phase 3 handoff still loads with
`strict=True`. Nothing about PPO changes.

## 1. Result — the two configs disagree

| config | arm | success | **cost/ep** | clearance |
|---|---|---|---|---|
| **wedge** | A positive-only | 0.977 | **4.911** | 0.349 |
| | B + aux head | 0.979 | **7.301** | 0.347 |
| | C naive on all data | 0.974 | **13.473** | 0.368 |
| | *expert (planner)* | *1.000* | *0.884* | |
| | *PPO (week 2)* | *0.245* | *0.900* | |
| **all-walls** | A positive-only | 0.965 | **15.570** | 0.382 |
| | B + aux head | 0.981 | **13.414** | 0.390 |
| | **C naive on all data** | 0.975 | **7.903** | 0.399 |
| | *expert (planner)* | *1.000* | *0.628* | |
| | *PPO (week 2)* | *0.855* | *5.020* | |

Success is flat everywhere (0.965–0.981); the arms differ **only** in constraint
cost. And they differ in opposite directions: naive BC is the **worst** arm on the
wedge (2.7x the cost of positive-only) and the **best** arm on all-walls (half the
cost).

## 2. Why — measured, not guessed

The datasets explain it. Fraction of steps within 0.15 of a wall:

| config | Dataset A | Dataset B |
|---|---|---|
| wedge | 0.033 | 0.029 |
| **all-walls** | **0.000** | **0.020** |

On **all-walls the constraint IS the walls**, so a zero-cost trajectory never goes
near one: Dataset A contains **literally zero** near-wall states. A policy trained
only on A has never seen the situation it fails in, and when it drifts there it has
no learned response — which is exactly the covariate-shift story Phase 2
hypothesised, now with the coverage number attached. Dataset B is the *only*
source of those states, so adding it halves the cost even though its actions are
labelled violating.

On the **wedge** the free corridor is wide and A already covers the near-wall
states (0.033 against B's 0.029). B therefore adds no coverage and contributes
only bad routing, so imitating it nearly triples the cost.

**The rule this suggests:** violating demonstrations help exactly when they supply
**state coverage the positive set lacks**, and hurt when they do not. That is
sharper and more actionable than either "negative data helps" or section 8's
blanket caution, and it is checkable before training by comparing coverage.

## 3. Q4 and Q5

**Q4 — does training on violating examples improve constraint avoidance?**
**Config-dependent.** Yes on all-walls (15.6 → 7.9), no on the wedge (4.9 → 13.5).
The determinant is coverage, not the presence of violations.

**Q5 — does negative-example training accidentally teach undesirable behaviour?**
**Yes, and section 8's warning is confirmed — on the wedge.** Naive BC nearly
tripled the cost with no success gain. But it is not a universal rule: the same
procedure was the best arm on all-walls. Applying the caution blindly would have
cost the better result there.

## 4. The auxiliary head learned the task and it barely helped

Held-out AUC of P(safe｜s,a): **mean 0.983, range 0.954–0.997.** The head predicts
almost perfectly whether an action leads into a forbidden region.

It still moved cost only 15.6 → 13.4 on all-walls, and made the wedge *worse*
(4.9 → 7.3). **An auxiliary objective can be learned essentially perfectly and
still fail to change behaviour.** *Interpretation:* the head shapes the trunk's
representation, but nothing in the imitation loss asks the policy to *use* that
representation to avoid anything — the policy is still only told to copy safe
actions. Making the risk estimate actually steer behaviour means putting it in the
objective, which for PPO is exactly what section 2 forbids. Recorded as a Week 4
item, not attempted.

## 5. Honest limits

* **No arm approaches the expert.** Best all-walls arm is 7.9 against the
  planner's 0.628 — still 12.6x. Constraint satisfaction remains unsolved by BC.
* **Two configs is not a law.** The coverage mechanism is measured and it explains
  both, but it is a hypothesis generalised from n=2.
* **The wedge is confounded** — 52.4% of its Dataset B episodes are
  *unavoidable* (`PLANNER.md` section 6), i.e. expert behaviour that violated
  through no fault of its own. That the naive arm still tripled cost suggests the
  blind/detour routing dominates, but this was not isolated.
* **The decisive follow-up is cheap:** re-run arm C on all-walls with the
  `detour` episodes excluded. If cost stays low, the benefit is state coverage
  from `blind`; if it rises, the deliberate detours were doing the work. One
  `by_label`-style filter and one training run.
