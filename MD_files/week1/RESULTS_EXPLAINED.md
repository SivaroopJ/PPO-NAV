# Results, explained

This is the long version of `RESULTS.md`. It contains **every result** from the project,
and it explains **every technical term** it uses, starting from the beginning. If you have
never implemented a reinforcement-learning algorithm, you should still be able to read
this top to bottom.

`RESULTS.md` is the same numbers with none of the explanation. Neither file depends on the
other — this one repeats everything.

---

## Part 0 — How to read this document

### The project in one paragraph

The goal was to implement PPO (a reinforcement-learning algorithm) from scratch and use it
to train an agent to navigate a grid to a goal tile. The risk in a project like this is
that you write both a new algorithm *and* a new environment, then nothing learns and you
cannot tell which half is broken. So the work was split: first prove the algorithm on
**CartPole-v1**, a standard task whose correct answer is publicly known, and separately
prove the environment by training a known-correct implementation (**Stable-Baselines3**) on
it. Only then combine the two. Both halves passed, and the combination reached provably
optimal behaviour.

### The one number that matters

Throughout, the headline metric is **optimality**, not raw reward. Raw reward is hard to
interpret — is 0.84 good? It depends entirely on the task. Optimality divides the reward
the agent actually got by the **best reward that was achievable from that exact starting
position**, which for this grid can be computed exactly (it is the shortest path). So:

* **optimality = 1.000** means the agent's behaviour is provably optimal. It cannot do better.
* **optimality = 0.18** (the random policy) means it captured 18% of what was available.

This normalisation is why we can say "the agent is optimal" rather than "the agent got 0.9667".

### One reading instruction, up front

Several of our learning-curve figures show our agent plateauing around **0.84** while the
reference implementation sits at **0.967**. That gap is *not* a worse policy — it is a
**logging bug**. About 13% of logged training episodes are phantom records with zero
length and zero return, which drags the plotted average down. Excluding them, the same
training data gives **0.9729**, matching the evaluated policy. Full diagnosis in
[Part V.3](#v3-phantom-zero-length-episodes-depress-every-training-curve). **Every training
curve in this project is affected; no evaluation number is.**

### A note on how the evaluation numbers were produced

`scripts/eval.py` takes a `--deterministic` flag which defaults to **false**. Every number
in this document was re-measured **with the flag explicitly set**, so all tables below are
greedy-policy evaluations. This matters more than it sounds: on the hazards configuration
the two modes differ enormously (see [IV.4](#iv4-hazards--8x8-5-terminating-lava-tiles-6-walls)),
and an earlier draft of these results, measured without the flag, overstated hazards
performance by about 11 percentage points of success rate.

---

## Part I — The vocabulary, from first principles

### I.1 The setup

**Reinforcement learning (RL)** is the branch of machine learning where a decision-maker
learns by trial and error rather than from labelled examples. Nobody tells it the right
answer; it tries things and receives numeric feedback.

**Agent** — the thing being trained. In our case, a neural network that looks at a grid and
picks a direction to move.

**Environment** — everything outside the agent. Our environment is `GridNav-v0`: a 5×5 grid
with the agent somewhere and a goal somewhere else.

**Observation** (often called **state**) — what the agent sees at one moment. Ours is a
list of 50 numbers, explained in [Part III](#the-observation).

**Action** — what the agent does. Ours is one of four choices: up, down, left, right.

**Action space** — the set of legal actions. Ours is `Discrete(4)`, meaning exactly four
distinct choices with no in-between. The alternative is a **continuous** action space,
where an action is a real number (a steering angle, a force), written `Box(...)`. PPO
handles both, but they need different network output layers; ours is discrete-only.

**Observation space** — the set of possible observations, written `Box(0, 1, (50,))`,
meaning "50 numbers, each between 0 and 1".

**Timestep** — one cycle of: agent observes, agent acts, environment responds.

**Episode** — one complete attempt at the task, from a fresh start until it ends. In our
grid: from the agent spawning somewhere until it reaches the goal or runs out of time.

**Reward** — the numeric feedback after a single timestep. Ours is `-0.01` for every step
taken (a small penalty that discourages wandering) and `+1.0` for reaching the goal.

**Return** — the *total* reward accumulated over a whole episode. This is what we actually
care about; individual rewards are just the pieces. When a report says "episodic return",
it means this.

**Discount factor (gamma, γ)** — a number just under 1 (ours is `0.99`) that makes reward
received sooner worth more than the same reward later. The **discounted return** is
`r₀ + γ·r₁ + γ²·r₂ + ...`. Two reasons it exists: it expresses genuine preference for fast
solutions, and mathematically it keeps the total finite for tasks that could go forever.
With γ = 0.99, reward 100 steps away is worth about 37% of immediate reward.

#### Termination vs truncation

**These are different things, and confusing them is the single most common silent bug in
goal-reaching tasks.**

* **Termination** — the episode ended *because of the rules of the task*. The agent reached
  the goal. The pole fell over. There is genuinely no future after this; future reward is
  zero, and that is a true fact about the world.
* **Truncation** — the episode was *cut short by an external time limit*. Our episodes stop
  after `4 × size` steps (20 on a 5×5 grid) so training does not stall on an agent that
  wanders forever. The world did not end; we just stopped watching.

Why it matters: the algorithm estimates "how much reward can I still expect from here?" On
**termination** the honest answer is zero. On **truncation** the honest answer is "quite a
lot, actually — I just stopped looking". If you treat truncation like termination, you
teach the agent that being near the goal at step 20 is worthless, which is precisely the
signal it needs. Handling this correctly is called **bootstrapping on truncation** (see
[bootstrapping](#bootstrapping) below), and our implementation does it — controlled by the
`bootstrap_on_truncation: true` setting.

Notably, the CleanRL reference implementation we diffed against does *not* do this: it
treats a time-limit cutoff as if the world ended. That is a deliberate, documented
divergence in our code, not a bug — and Stable-Baselines3 does bootstrap, which is part of
why SB3 is the fair comparison for our grid.

#### Policy and value

**Policy** — the agent's strategy: a function from observation to action. Written π.

**Stochastic policy** — the policy outputs a *probability* for each action ("70% up, 20%
left, 10% right") and one is sampled at random. This randomness is how the agent explores
alternatives it might not otherwise try. PPO always trains a stochastic policy.

**Greedy / deterministic policy** — always take the single highest-probability action, no
sampling. This is how you *use* a trained agent when you want its best behaviour. The
difference between these two modes is large and is the source of the reading instruction in
Part 0.

**Value function, V(s)** — a *prediction* of how much total future reward the agent expects
from observation `s` onward, if it keeps following its current policy. It is a learned
estimate, not a fact.

**Actor** and **critic** — PPO trains two networks. The **actor** *is* the policy (it picks
actions). The **critic** *is* the value function (it predicts returns). The critic never
acts; it exists purely to make the actor's training signal less noisy. Ours are two
separate 64-64 networks with `tanh` activations.

**Rollout** — a batch of experience collected by running the current policy for a fixed
number of steps and recording everything (observations, actions, rewards, and so on).

**On-policy** — PPO learns only from data collected by its *current* policy. After each
update the old data is thrown away. This is simpler and more stable than the alternative
(**off-policy**, which reuses old data), but less sample-efficient — it needs more
environment interaction to learn the same amount.

### I.2 What PPO actually does

**PPO** is Proximal Policy Optimization. "Proximal" means *nearby*: its defining idea is
that each update should move the policy only a small distance from where it was.

**Why**: in supervised learning a too-large step just means a bad prediction you can
correct next batch. In RL, a too-large step changes the *policy*, which changes what data
you collect next, which can destroy performance irrecoverably. RL can fall off a cliff and
never come back. PPO's whole design is a cheap guardrail against that.

**Advantage, A(s,a)** — "how much better was this action than what I typically do from this
state?" Computed as (actual return achieved) − (what the critic predicted). Positive
advantage means the action beat expectations, so make it more likely; negative means make
it less likely. Subtracting the critic's prediction is what makes the training signal
low-noise: without it, every action taken in a generally-good state looks good.

**Importance ratio** — the probability the *new* policy assigns to an action, divided by the
probability the *old* policy assigned when the data was collected. A ratio of 1.0 means
nothing changed; 1.5 means the new policy is 50% more likely to take that action.

**The clipped surrogate objective** — PPO's core. It multiplies advantage by the importance
ratio, but **clips** the ratio to the range `[1−ε, 1+ε]` (ours: ε = `clip_coef` = 0.2, so
`[0.8, 1.2]`). The effect: once an update has moved an action's probability more than 20%,
pushing further yields no additional benefit in the objective, so the optimiser stops
bothering. This is the "proximal" guardrail, and it is a remarkably cheap one — a single
`min()` and a `clamp()`.

**Value loss** — the critic's own training signal: squared error between its prediction and
the actual return observed. Weighted by `vf_coef` (0.5) when added to the total loss.

**Clipped value loss** (`clip_vloss: true`) — the same clipping idea applied to the critic,
limiting how far its predictions can move per update.

**Entropy** — a measure of how *undecided* a probability distribution is. Maximum entropy
means all actions equally likely; zero entropy means the policy always picks the same
action with certainty. For 4 actions, maximum entropy is `ln 4 ≈ 1.386` — a number that
appears constantly in our logs, because every policy starts there.

**Entropy bonus** (`ent_coef` = 0.01) — a small reward for *staying* undecided, added to the
objective. Without it, a policy can prematurely lock onto the first vaguely-successful
strategy and stop exploring — called **premature convergence** or **entropy collapse**.

**Update epochs and minibatches** — after collecting a rollout, PPO does not take one
gradient step; it reuses that data several times. Ours: `update_epochs: 4` full passes,
each split into `num_minibatches: 4` chunks, so 16 gradient steps per rollout. Reusing data
is what makes PPO reasonably sample-efficient despite being on-policy — and clipping is
what keeps that reuse from over-fitting the policy to one batch.

<a name="bootstrapping"></a>
**Bootstrapping** — using your own current estimate as a stand-in for an unknown future.
Instead of waiting to see the whole episode's reward, you take a few real steps and then
add the critic's prediction for the rest. "Bootstrapping on truncation" means: when an
episode is cut off by the time limit, add `γ · V(final observation)` to account for the
reward the agent *would* have gone on to collect.

**GAE — Generalized Advantage Estimation** — the method for computing advantages, with a
dial called **`gae_lambda`** (λ) that trades two kinds of error against each other:

* **λ = 1.0** — use the actual observed return. **Unbiased** (correct on average) but
  **high variance** (extremely noisy, since one episode's luck dominates).
* **λ = 0.0** — trust the critic almost entirely. **Low variance** (stable) but **biased**
  (systematically wrong wherever the critic is wrong).
* **λ = 0.95** (ours) — a blend, and the standard default.

**Bias** means consistently off-target; **variance** means scattered. You generally cannot
reduce both, and λ is where PPO exposes that trade-off as a knob. We ablated it — see
[Part IV.6](#iv6-ablation--gae-vs-no-gae).

### I.3 The knobs (hyperparameters)

Every setting in `configs/gridnav_v0.yaml`, what it does, and what goes wrong if it is
mis-set.

| setting | ours | what it does | if wrong |
|---|---|---|---|
| `total_timesteps` | 500,000 | how many environment steps to train for | too few and it never converges; also see LR annealing below |
| `num_envs` | 8 | how many copies of the environment run in parallel | more gives less noisy gradients but **fewer** gradient steps per timestep budget |
| `num_steps` | 128 | steps collected per environment before each update | with `num_envs`, sets batch size: 8 × 128 = **1024** |
| `learning_rate` | 2.5e-4 | how big each gradient step is | too high diverges; too low never arrives |
| `anneal_lr` | true | decay LR linearly to zero over the run | **see the warning below** |
| `gamma` | 0.99 | discount factor | too low makes the agent short-sighted about distant goals |
| `gae_lambda` | 0.95 | the bias/variance dial from I.2 | see the ablation |
| `update_epochs` | 4 | passes over each rollout | too many over-fits to one batch |
| `num_minibatches` | 4 | chunks per pass → 16 gradient steps/rollout | — |
| `clip_coef` | 0.2 | the ε of the clipped objective | too large loses the guardrail; too small stalls learning |
| `clip_vloss` | true | apply clipping to the critic too | — |
| `ent_coef` | 0.01 | strength of the entropy bonus | too low collapses exploration; too high prevents committing |
| `vf_coef` | 0.5 | weight of critic loss in the total | — |
| `max_grad_norm` | 0.5 | **gradient clipping** — rescale gradients whose total magnitude exceeds this | without it, one freak batch can wreck the network |
| `norm_adv` | true | **advantage normalisation** — rescale advantages per minibatch to mean 0, std 1 | keeps step sizes consistent as reward scale changes |
| `target_kl` | null (off) | optional early-stop if the policy moved too far | a second guardrail; unused here |
| `bootstrap_on_truncation` | true | the truncation handling from I.1 | the #1 silent bug for goal-reaching tasks |

**Orthogonal initialisation** — the networks' starting weights are set using orthogonal
matrices with specific scaling factors (√2 for hidden layers, **0.01 for the policy output
layer**, 1.0 for the value output). The tiny 0.01 on the policy head is deliberate: it makes
the initial policy nearly uniform across actions, so the agent starts by exploring rather
than by arbitrarily favouring whichever action random initialisation happened to like. This
is one of those details that silently costs you a working agent if you skip it.

> **Warning about `anneal_lr`.** The learning rate decays to zero across *whatever*
> `total_timesteps` you set. So shortening a run does not just truncate the curve — it
> changes the entire optimisation trajectory, because the run spends proportionally more of
> its life at a near-zero learning rate. This is why our CartPole gate needs 500k steps and
> not the 150k originally planned: at 150k even a *known-correct* implementation scores
> only ~315, so a 150k gate would have had us debugging working code.

### I.4 The diagnostics

These are the numbers you watch during training. Reading them correctly is most of the
skill in debugging RL.

**`episodic_return`** — total reward per episode. **The only metric that directly answers
"is it learning?"** Everything else is supporting evidence.

> **Losses are meaningless in RL.** This deserves emphasis because it is counter-intuitive
> to anyone from supervised learning. In supervised learning, falling loss means progress.
> In PPO, the policy loss drifts toward ~0 whether the agent is learning brilliantly or
> doing nothing, because the objective is defined relative to a policy that is itself
> moving. A run can have perfectly healthy-looking losses and have learned nothing. Only
> `episodic_return` tells you.

**`explained_variance` (ev)** — how good the critic's predictions are. 1.0 = perfect;
0.0 = no better than guessing the average; **negative = worse than guessing the average**.
Healthy training climbs toward 1. Persistently near zero or negative usually means a bug in
how returns or advantages are computed — if the critic is useless, the advantages are noise,
and the agent is learning from nothing.

> **The negative-ev artifact.** On a *solved* task, ev can crash to a large negative number
> and this is meaningless. Once every episode returns nearly the same value, the variance of
> the thing being predicted approaches zero — and ev divides by that variance. A denominator
> near zero makes the metric explode. We saw exactly this on CartPole: ev peaked at 0.97,
> then ended at −5.5, while the critic's actual squared error was 9.6e-07 (essentially
> perfect). **Read the peak, not the final value.**

**`approx_kl`** — an estimate of **KL divergence**, a measure of how far the updated policy
has moved from the pre-update policy. Healthy band: roughly 0.01–0.03. Above ~0.1, updates
are too aggressive and the run may collapse. Very near zero means updates are doing almost
nothing.

**`clipfrac`** (clip fraction) — the proportion of samples where the clipping actually
activated, i.e. where the update *wanted* to move further than allowed. Healthy: ~0.05–0.3.
At ~0 the guardrail is never touched (updates are tiny); at ~1 nearly everything is being
clamped (updates are far too large).

**`entropy`** — as defined in I.2. Should start at `ln 4 ≈ 1.386` for a 4-action task and
decline *slowly* as the policy grows confident. Collapsing to near zero within the first few
thousand steps means premature convergence — raise `ent_coef`. Staying pinned at 1.386
forever means the policy is not learning at all, which is a useful early bug signal.

**`SPS`** (steps per second) — throughput. Purely a speed measure; says nothing about
correctness.

---

## Part II — Measurement vocabulary

**Seed** — the number that initialises all randomness (network weights, environment layouts,
action sampling). RL results vary substantially between seeds, so **a single seed tells you
almost nothing**. We ran 3 seeds for every configuration. When two seeds work and one does
not, that is normal RL variance; when none work, you have a bug.

<a name="stochastic-vs-deterministic-evaluation"></a>
**Stochastic vs deterministic evaluation** — the most important distinction for reading our
figures.

* **During training**, the agent acts **stochastically** — sampling from its probability
  distribution to keep exploring. Even a perfect policy that assigns 95% to the right move
  will take a wrong move 5% of the time. On a task with a 20-step limit, those mistakes
  cost real reward.
* **During evaluation**, we run the policy **deterministically** — always its best action.
  This is the policy's actual quality.

**Every table in Part IV is deterministic evaluation, 500 episodes, seed 0** (with
`--deterministic` explicitly passed — it is not the default).

How much the two modes differ is *task-dependent*, and our results show both extremes:

| configuration | stochastic | deterministic | which is better |
|---|---|---|---|
| v0 (5×5) | optimality 1.000 | optimality 1.000 | identical |
| hazards | success 0.57, optimality 0.06 | success 0.45, optimality **−0.09** | **sampling wins** |

On v0 the policy is so confident that sampling essentially always picks the best action, so
the modes agree. On hazards they invert: the greedy policy is *worse*. A deterministic
policy that walks into lava does so **every single time** from that state, while a sampling
policy occasionally steps aside and escapes. Random exploration is acting as an accidental
safety mechanism. This is a genuine property of the trained policy, not a measurement
artifact, and it is why the hazards agent should be described as unreliable rather than
merely mediocre.

Note also that only the deterministic mode is exactly reproducible. Repeated stochastic
evaluations of one hazards checkpoint gave optimality 0.048, 0.066 and 0.087 — the action
sampling is not covered by `--seed`, which fixes only the episode layouts.

**Mean ± std, and SEM** — we report e.g. `0.9669 +/- 0.0147 (sem 0.0007)`. The **standard
deviation (std)** describes spread across individual episodes — episodes differ because the
agent spawns at different distances from the goal. The **standard error of the mean (SEM)**
is std ÷ √n, and describes uncertainty in *the average itself*. A large std with a tiny SEM
(exactly our case) means: individual episodes vary a lot, but we ran enough of them that the
average is known precisely.

**Optimality ratio** — as defined in Part 0: achieved return ÷ best achievable return from
that same start. For our grid the best is computable exactly, since the shortest path length
is just the **Manhattan distance** (horizontal + vertical distance, since diagonal moves do
not exist).

**Success rate** — fraction of episodes that reached the goal. Note that this must mean
*reached the goal* and nothing else — a bug in exactly this definition is documented in
[Part V](#part-v--what-broke).

**Cost** — a *separate* penalty signal tracked alongside reward, used for safety
constraints. Ours counts lava-tile contacts. **It is deliberately kept out of the reward.**
Folding a safety penalty into reward forces you to hand-tune an exchange rate between "reach
the goal" and "avoid danger"; keeping it separate lets you instead state a hard budget
("succeed as often as possible, subject to hitting lava less than 5% of the time"), which is
the **constrained RL** formulation.

**Baseline, oracle, ceiling** — three reference points. The **baseline** is a random policy:
the floor you must beat, and measuring it is the cheapest guard against fooling yourself.
The **oracle** is Stable-Baselines3's PPO, a well-tested implementation used as a
known-correct comparison. The **ceiling** is the mathematical best possible (shortest path).

**Ablation** — deliberately removing or changing one component to measure its contribution.

**Zero-shot transfer** — evaluating a policy on a task variant it was *never trained on*,
with no additional training. It tests whether the agent learned a general strategy or
memorised a specific one.

**Mutation testing** — verifying that a test actually works by deliberately re-introducing
the bug and confirming the test fails. A regression test that passes against both the broken
and the fixed code is worthless. We did this for both new tests.

---

## Part III — The environment and the strategy

### The strategy

PLAN.md's central rule: **never debug a new algorithm and a new environment at the same
time.** If nothing learns, you cannot tell whether the GAE computation is wrong or the
reward function is simply unlearnable. So:

1. Verify the **algorithm** on CartPole-v1, where the correct answer (~500) is known.
2. Verify the **environment** with SB3's PPO, which is known-correct, so any failure is the
   environment's fault.
3. Only then combine them.

Both were done before our PPO ever touched the grid. This is why the CartPole gate exists.

### GridNav-v0

* `size × size` grid, default 5×5. Agent and goal both spawn at random positions each episode.
* **Actions**: `Discrete(4)` — up, down, left, right.
* **Reward**: `-0.01` per step, `+1.0` for reaching the goal.
* **Ends**: *terminates* on reaching the goal; *truncates* at `max_steps = 4 × size` (20 on 5×5).

<a name="the-observation"></a>
* **Observation**: `Box(0, 1, (2·size², ))` — two **one-hot planes**, flattened. A one-hot
  plane is a grid of zeros with a single 1.0 marking a position. One plane marks the agent,
  one marks the goal; they are flattened into a single 50-number list for a 5×5 grid. This
  representation keeps all values in [0,1] (neural networks train poorly on raw unscaled
  coordinates) and extends naturally to more planes for later features. Its one significant
  drawback is documented in [Part VI](#vi1-zero-shot-size-transfer-is-architecturally-impossible).

**Ramp features**, each behind a config flag and each adding its own observation plane:
walls (impassable, small bump penalty), hazards (lava: −1 reward, ends the episode),
reward tiles (one-time bonuses), moving goal (the goal random-walks every *k* steps), and
grid size.

---

## Part IV — Results

All evaluation numbers: `scripts/eval.py`, **deterministic policy, 500 episodes, seed 0**.

### IV.1 The gate — CartPole-v1

**CartPole** is the standard beginner RL task: balance a pole on a moving cart. Reward is
+1 per timestep survived, capped at 500. Solving it means ~500.

500k steps, 3 seeds. The gate required ≥450 on at least 2 of 3 seeds.

| seed | mean return (last 10% of training) | ev (peak) | entropy (end) | approx_kl (max) | clipfrac (max) |
|---|---|---|---|---|---|
| 1 | **499.0** | 0.972 | 0.313 | 0.0057 | 0.062 |
| 2 | **499.0** | 0.942 | 0.291 | 0.0081 | — |
| 3 | **499.0** | 0.969 | 0.429 | 0.0074 | — |

**PASSED 3/3.** For comparison, the known-good reference implementation
(`reference/ppo_cleanrl_ref.py`) scores **490** at the same budget.

**What these numbers mean.** 499.0 out of a 500 maximum, on all three seeds with no
variance between them, is as clean as this task gets. The supporting diagnostics agree:
the critic reached ev 0.94–0.97 (near-perfect predictions), and entropy declined from
`ln 2 ≈ 0.693` (two actions here, not four) to ~0.3, meaning the policy became confident but
never collapsed. `approx_kl` at ~0.007 is below the 0.01–0.03 healthy band, and `clipfrac`
at 0.06 is at the low edge — both signatures of the learning-rate schedule spending the back
half of the run near zero. That is a property of these hyperparameters, not a defect, and it
is the same signature the reference implementation shows.

**Conclusion: the algorithm is correct.** Everything after this point can be attributed to
the environment or the configuration, not to the PPO implementation.

### IV.2 GridNav-v0 vs the SB3 oracle

500k steps, 3 seeds each. Figure: `figures/gridnav_ppo_vs_sb3.png`.

| policy | return | success | mean length | optimality |
|---|---|---|---|---|
| random | 0.177 ± 0.526 | 34.1% | 16.31 | 0.18 |
| SB3 PPO (oracle) | 0.967 ± 0.015 | 100% | 3.31 | 1.000 |
| **ours, seed 1** | 0.9669 ± 0.0147 | 100% | 3.31 | **1.000** |
| **ours, seed 2** | 0.9668 ± 0.0148 | 100% | 3.32 | **1.000** |
| **ours, seed 3** | 0.9668 ± 0.0147 | 100% | 3.32 | **1.000** |
| shortest path (ceiling) | 0.967 | 100% | — | 1.000 |

**What these numbers mean.** Our implementation matches both the oracle and the
mathematical ceiling, on every seed. Mean episode length 3.31 is not merely "close to" SB3's
3.31 — it is the same number, because both are walking shortest paths and the average
shortest path on a 5×5 grid with random endpoints is 3.31 steps. There is no room left to
improve. `figures/rollout.png` confirms it visually: every recorded episode takes a
shortest path.

**Read the figure with Part V.3 in mind.** In `gridnav_ppo_vs_sb3.png` our curve plateaus
near 0.84 while SB3's sits at 0.967. That gap is the phantom-episode logging bug, not a
quality gap. SB3's curve is unaffected because it uses its own episode bookkeeping rather
than ours.

### IV.3 8×8 grid

1M steps, 3 seeds.

| seed | return | success | length | optimality |
|---|---|---|---|---|
| 1 | 0.8987 ± 0.2436 | 96.2% | 6.33 | 0.949 |
| 2 | 0.9465 ± 0.0262 | 100% | 5.35 | **1.000** |
| 3 | 0.9341 ± 0.1286 | 99.0% | 5.59 | 0.987 |

**What these numbers mean.** Near-optimal but, for the first time, **not identical across
seeds** — v0 matched to three decimal places, here seeds range 0.949 to 1.000. This is the
expected consequence of a harder optimisation problem: the grid has 64 cells instead of 25,
the observation is 128 numbers instead of 50, and the time limit is 32 steps instead of 20,
so the agent must plan further ahead. Seed variance appearing exactly where the task gets
harder is a healthy sign, not a worrying one — and it is the reason for running 3 seeds.

Note the critic did extremely well here: `explained_variance` peaked at **0.9995**.

<a name="iv4-hazards--8x8-5-terminating-lava-tiles-6-walls"></a>
### IV.4 Hazards — 8×8, 5 terminating lava tiles, 6 walls

1M steps, 3 seeds. Figure: `figures/gridnav_hazards_cost.png`.

Greedy (deterministic) evaluation — the honest headline:

| seed | return | success (goal reached) | cost | length | optimality |
|---|---|---|---|---|---|
| 1 | −0.0879 ± 0.9566 | 45.4% | 0.248 | 12.09 | **−0.093** |
| 2 | −0.0792 ± 0.9560 | 45.8% | 0.242 | 12.19 | **−0.084** |
| 3 | −0.1129 ± 0.9584 | 44.4% | 0.256 | 12.14 | **−0.119** |

Sampling (stochastic) evaluation of the same checkpoints, for contrast:

| seed | success | cost | length | optimality |
|---|---|---|---|---|
| 1 | 56.0–58.2% | 0.33–0.35 | 8.5 | 0.05–0.09 |
| 2 | 55.2–58.0% | 0.36–0.37 | 8.4 | 0.02–0.08 |
| 3 | 56.6–57.0% | 0.36 | 8.3 | 0.05–0.06 |

**This is the one configuration our PPO does not solve, and it should be stated plainly
rather than buried.** Greedily, the agent reaches the goal **45%** of the time and achieves
**negative** optimality — meaning its average return is worse than zero, i.e. worse than an
agent that stood still and let the clock run out.

**Two things make this worse than it first appears.**

*The greedy policy is worse than the sampling one.* Success drops from ~57% to ~45% and
episode length rises from ~8.5 to ~12.1 when you remove the randomness. As explained in
Part II, a deterministic policy that walks into lava repeats that mistake identically every
time, whereas sampling sometimes stumbles out of it. When exploration noise is
*load-bearing* for your safety performance, the policy has not learned to avoid hazards —
it has learned a strategy that only survives because it is executed imperfectly.

*The negative optimality is real, not just harsh normalisation.* A single −1.0 lava death
more than cancels a +1.0 success, so with a 45% success rate against a ~25% death rate the
average return lands just below zero.

**Why it is hard.** `explained_variance` peaks at only **0.37**, against 0.87 on v0 and
0.9995 on 8×8. The reason is structural: with terminating hazards, an episode's return is
**bimodal** — roughly +0.9 (reached the goal) or −1.0 (died), with little in between. From a
given state the critic cannot know which will happen, so predicting the average is
genuinely hard, and the advantages built on those predictions are correspondingly noisy.
Residual entropy is also high (0.496 versus 0.239 on v0) — the policy never became
confident, which is exactly what an agent facing irreducible uncertainty looks like, and it
is consistent with the greedy-vs-sampling inversion above.

**The cost curve** falls from **0.62 to 0.33** over 1M steps (stochastic, training-time):
the agent does learn to avoid lava, it just does not finish the job. Because cost is tracked
separately from reward, this figure is exactly the input a constrained-RL method needs.

**A caveat about this configuration.** It changes **three things at once** relative to v0 —
grid size, hazards, *and* walls. So while we can say the agent underperforms here, we cannot
attribute that to hazards specifically without further runs. See
[Part VII.1](#vii1-disentangle-the-hazards-configuration).

### IV.5 Moving goal

The goal takes a random walk every *k* steps (`goal_move_every: k`). This is the sharpest
test of whether the policy genuinely *reads* the goal channel in its observation or has just
memorised a fixed target.

**(a) How does performance degrade as the goal moves faster?**
Static-trained policy, evaluated zero-shot:

| `goal_move_every` | return | success | length | optimality |
|---|---|---|---|---|
| 0 (static; control) | 0.9669 ± 0.0147 | 100% | 3.31 | 1.000 |
| 3 | 0.9653 ± 0.0162 | 100% | 3.47 | 0.998 |
| 2 | 0.9648 ± 0.0164 | 100% | 3.52 | 0.998 |
| 1 (every step) | 0.4099 ± 0.5861 | 52.0% | 11.01 | 0.424 |
| 1, random policy | 0.2158 ± 0.5392 | 37.4% | 15.82 | 0.223 |

Performance is essentially flat down to k=2, then falls off a cliff at k=1.

**(b) Does a static-goal policy transfer zero-shot to a moving goal?**

At k=3 — **yes, completely**, and training on it buys nothing at all:

| policy, evaluated at k=3 | optimality |
|---|---|
| static-trained, zero-shot | 0.998 |
| trained at k=3, seeds 1 / 2 / 3 | 0.998 / 0.998 / 0.998 |

Identical to four decimal places. **`goal_move_every: 3` is saturated** — too easy to
distinguish the two conditions, so as an experiment it answers nothing. That itself is a
finding, and it motivated re-running the experiment at k=1, where it does separate:

| policy, evaluated at k=1 | optimality | success | length |
|---|---|---|---|
| random | 0.223 | 37.4% | 15.82 |
| static-trained, zero-shot | 0.424 | 52.0% | 11.01 |
| **trained at k=1**, seeds 1 / 2 / 3 | **0.977 / 0.969 / 0.970** | 99.8 / 99.2 / 99.4% | 5.36 / 5.51 / 5.62 |

**What these numbers mean.** Training more than doubles optimality at k=1 (0.424 → ~0.97),
which proves the collapse was a **policy limitation, not a task ceiling** — the task was
nearly solvable all along. Two conclusions follow:

1. **The policy does condition on the goal channel.** It re-plans from the current
   observation at every step, so a slowly drifting goal is simply a new target each time.
   Nothing about the static-goal training had to change for k=2 or k=3 to work.
2. **Greedy re-planning alone is not sufficient** when the goal moves as fast as the agent.
   That regime requires something like interception rather than pursuit, and it has to be
   learned — it is not an emergent freebie.

<a name="iv6-ablation--gae-vs-no-gae"></a>
### IV.6 Ablation — GAE vs no GAE

`configs/gridnav_gae1.yaml` is v0 with `gae_lambda: 1.0` (pure Monte-Carlo returns; the
`tests/test_gae.py` suite pins that this degenerates exactly to the return-to-go, so the
comparison is meaningful). Figure: `figures/ablation_gae.png`.

| | optimality (3 seeds) | explained_variance (peak, 3 seeds) |
|---|---|---|
| λ = 0.95 (GAE) | 1.000 / 1.000 / 1.000 | 0.866 / 0.832 / 0.836 |
| λ = 1.0 (no GAE) | 1.000 / 1.000 / 1.000 | 0.830 / 0.783 / 0.807 |

**Null result on final performance**, and the learning curves are visually indistinguishable.
GAE does fit the critic consistently better — in exactly the direction the bias/variance
argument predicts — but it changes nothing about the resulting policy.

**What this means, stated carefully: this is a fact about the task, not about GAE.** v0 is
solved by roughly 50,000 steps, long before advantage-estimate quality becomes the limiting
factor. An ablation can only measure what the task is sensitive to. The honest conclusion is
"v0 cannot discriminate these settings", and the fix is to re-run on hazards, where
`explained_variance` tops out at 0.37 and advantage quality plainly *is* the binding
constraint.

### IV.7 Training diagnostics across configurations

Seed 1 of each, for comparison. Not in `RESULTS.md`.

| config | entropy (end) | ev (peak) | approx_kl (max) | clipfrac (max) | SPS |
|---|---|---|---|---|---|
| v0 (5×5) | 0.239 | 0.866 | 0.0071 | 0.019 | ~2053 peak |
| 8×8 | 0.301 | **0.9995** | 0.0097 | 0.043 | ~1566 |
| moving goal k=1 | **0.062** | 0.780 | 0.0049 | 0.015 | ~862 |
| hazards | **0.496** | **0.368** | 0.0054 | 0.015 | ~1316 |

**What the contrast says.** Entropy is the clearest signal here. The k=1 moving-goal policy
ends at **0.062** — extremely confident, because chasing a fast goal has exactly one right
answer at each step. The hazards policy ends at **0.496**, still highly uncertain after a
million steps, because in a minefield it genuinely does not know which way is safe. The
critic numbers tell the same story from the other side: 0.9995 on 8×8 (a fully predictable
task) against 0.368 on hazards (a bimodal, luck-dependent one).

`approx_kl` and `clipfrac` are low everywhere (below the 0.01–0.03 and 0.05–0.3 healthy
bands). This is the learning-rate-annealing signature described in I.3, is shared by the
known-good reference implementation, and is not itself a defect — but it does suggest these
runs are leaving some learning speed on the table, which is what the `ent_coef` and
learning-rate sweeps in Part VII would explore.

---

<a name="part-v--what-broke"></a>
## Part V — What broke

### V.1 `is_success` counted lava deaths as successes

**The bug.** `envs/grid_nav.py` computed `terminated` for reaching the goal, then OR-ed
hazard termination into **the same variable**, then passed that variable to the info
dictionary as the success flag:

```python
terminated = bool(np.array_equal(self._agent, self._goal))   # true success
...
terminated = terminated or self.cfg.hazard_terminates        # now also lava deaths
return ..., self._get_info(terminated, cost)                 # logged as is_success
```

The mistake is conceptual, not syntactic: `terminated` and *won* are only the same thing
when nothing except winning can end an episode. Add lava, and they diverge.

**Why it was silent.** Nothing crashed. All 75 tests passed. The reported hazard success
rate was **91.6–92.4%** — a plausible, even encouraging-looking number. Had it gone into a
writeup unexamined, it would have claimed more than double the real performance.

**How it was caught.** Arithmetic incoherence across three metrics that are supposed to
agree. A policy cannot simultaneously reach the goal 92% of the time, hit lava 35% of the
time, and capture only 5.7% of the achievable return. Checking `episodes.csv` confirmed it
directly: **33,236 episodes had negative return *and* `is_success=1`**.

**The fix.** Capture goal-reaching in its own variable, before the hazard branch.

**Verification.** Two new tests, both **mutation-tested**: `test_hazard_death_is_not_a_success`
fails against the old code and passes against the new, and
`test_goal_still_counts_as_a_success_with_hazards_enabled` confirms the fix did not simply
zero out real wins. A direct 3,000-episode sweep found 2,442 lava deaths, none reported as
successes. The corrected success rate is **56.6–58.2%**, matching the ~57% predicted from
the arithmetic before the fix was written.

### V.2 The constraint figure had nothing to plot

**The bug.** `ppo/utils.py` wrote episode cost into `episodes.csv` but never to TensorBoard.
So `plot_curves.py --metric cost` — the promised constraint deliverable — had **no data
series to read**. The plot command did not error; there was simply nothing there.

**Why it matters.** This is a repeat of the project's checklist item 0: *check that the
chart you are relying on actually exists.* That rule was written after an earlier incident
where a reference run silently logged no `episodic_return` at all, making a run that had
learned nothing indistinguishable from one that had. Same failure mode, different metric.
A missing series looks identical to a flat one if you never inspect the list of series.

**The fix.** Log `charts/episodic_cost` and `charts/is_success` as scalars alongside return
and length. `figures/gridnav_hazards_cost.png` exists only because of this.

**Related, and now also fixed.** `EpisodeCostWrapper` — which accumulates cost over a whole
episode — was never actually applied by `make_vector_env`, so the logged cost was the *final
step's* cost, not an episode total. These are equivalent while `hazard_terminates: true`
(lava can only be touched once, since touching it ends the episode), so every number in this
document is correct as reported; the wrapper would have silently under-counted the moment
that flag was set to false. `make_env` now applies it. On a 4-hazard non-terminating config
one batch of episode ends gives accumulated cost `[0 1 4 0]` against final-step cost
`[0 0 1 0]`. See [Part VII.6](#vii6-apply-episodecostwrapper).

<a name="v3-phantom-zero-length-episodes-depress-every-training-curve"></a>
### V.3 Phantom zero-length episodes depress every training curve

**The bug.** About **13.2%** of logged training episodes are records with
`episodic_length = 0`, `episodic_return = 0.0`, and `is_success = 1`. No such episode
happened — an episode of length zero is not a thing.

**The effect.** They are averaged into every plotted curve as if they were real zero-scoring
episodes. On GridNav-v0, the final-2000-episode mean is **0.8375** with the phantoms
included and **0.9729** without — and the true evaluated policy scores 0.9669. So the entire
gap between our plotted curve and SB3's is this artifact.

**Root cause.** An interaction between `AutoresetMode.SAME_STEP` and gymnasium's vector
`RecordEpisodeStatistics`. When an episode ends immediately after an autoreset, the wrapper
emits a second, zeroed statistics record. Reproduced on a 2-env toy:

```
t=19  mask [1 1]  r [-0.2 -0.2]  l [20 20]  trunc [1 1]   <- real episode ends
t=20  mask [0 1]  r [0.]         l [0]      term [0 1]    <- phantom
```

**Scope — this is a reporting bug, not a training bug.** The phantom records exist only in
the logging path (`ppo/utils.py` reads `infos["episode"]`). They are not in the rollout
buffer, so PPO never trained on them, and evaluation constructs its own environment and is
unaffected. Every *evaluation* number in this document is correct as reported. Every
*training curve* is depressed by roughly 13%.

**How it was caught.** Verifying this document's tables against fresh measurements. The
tell was an internal contradiction: the final 2000 training episodes had mean length 2.35
and 100% success, which arithmetically implies a return near 0.976 — yet the logged mean
was 0.8375. Two numbers from the same rows disagreed, so one of them had to be wrong.

**FIXED.** `Logger.log_step_infos` now drops records with `episodic_length == 0` and counts
them, printing the tally at `close()` so the drop is never silent. `plot_curves.py` applies
the same filter when reading CSVs, which repairs the runs already on disk without repeating
them. All figures have been regenerated. Guarded by four tests in `tests/test_logging.py`,
including a positive control (`test_gymnasium_still_emits_the_phantom_records`) that fails
if upstream ever fixes the wrapper, so the filter cannot quietly become dead code.

Measured phantom rates, and the correction each produced on the last 2000 episodes:

| run | records | phantom | logged | real |
|---|---|---|---|---|
| v0, seeds 1–3 | ~136,600 | 12.7–12.8% | 0.8322–0.8375 | **0.9728–0.9730** |
| hazards, seeds 1–3 | ~90,800 | 9.8–9.9% | 0.1430–0.1749 | **0.1679–0.1949** |

The v0 figure of 0.9729 predicted in this section is reproduced to four decimal places.

Still worth reporting upstream: the interaction between `AutoresetMode.SAME_STEP` and
gymnasium's vector `RecordEpisodeStatistics` looks like a library bug, not a misuse.

### V.4 A footgun worth knowing: `--deterministic` defaults to false

Not a bug — `scripts/eval.py` documents the flag — but worth recording, because an earlier
draft of these results was measured without it and consequently **overstated hazards success
by about 11 percentage points** while reporting positive optimality where the greedy policy
in fact scores negative. Two lessons generalise: a default that silently changes what a
headline number *means* is dangerous, and any evaluation you cannot reproduce exactly
(stochastic sampling is not covered by `--seed`) should be run several times before being
quoted to three decimal places.

---

## Part VI — Limitations

<a name="vi1-zero-shot-size-transfer-is-architecturally-impossible"></a>
### VI.1 Zero-shot size transfer is architecturally impossible

The observation is two flattened one-hot planes, so its length is `2 · size²` — **50** on a
5×5 grid, **128** on 8×8. A neural network's first layer has a fixed input width, so a 5×5
policy cannot even be *loaded* into an 8×8 environment:

```
RuntimeError: size mismatch for actor.0.weight:
  copying a param with shape torch.Size([64, 50]) ...
  the shape in current model is torch.Size([64, 128])
```

This is a consequence of the observation design, not a bug. The "generalise to unseen
layouts" experiment is still fully covered — `eval.py` randomises start and goal every
episode, so all 500-episode numbers above already measure layout generalisation. But
generalisation *across grid sizes* requires a size-agnostic observation; see
[Part VII.5](#vii5-size-agnostic-observations).

### VI.2 ~~Every committed figure is affected by the phantom-episode bug~~ RESOLVED

`figures/gridnav_ppo_vs_sb3.png`, `figures/ablation_gae.png` and
`figures/gridnav_hazards_cost.png` were all generated before V.3 was discovered, so each
under-reported our agent by roughly 13%. SB3's curve in the comparison figure is *not*
affected (it uses its own bookkeeping), which made the comparison figure actively
misleading rather than merely pessimistic: it understated one series and not the other.

**All figures have been regenerated with the V.3 fix applied** (plus
`figures/gridnav_sb3_only.png`, which was unaffected but re-made for consistency). They are
safe to use in a writeup. The runs were not repeated — `plot_curves.py` filters the phantom
rows out of the existing `episodes.csv` files, so the repair cost seconds rather than hours.

### VI.3 v0 saturates too fast for ablations

The 5×5 grid is solved in roughly 50k of the 500k-step budget. Any ablation run there
measures differences that have already stopped mattering, which is exactly what happened
with GAE. Ablations belong on hazards.

### VI.4 The hazards configuration confounds three variables

It changes grid size, adds hazards, and adds walls simultaneously, so its underperformance
cannot be attributed to any one of them.

---

## Part VII — Work left to do

<a name="vii0-filter-phantom-episodes-from-logging"></a>
### VII.0 ~~Filter phantom episodes from logging~~ DONE
Records with `episodic_length == 0` are dropped in `ppo/utils.py` before logging and in
`plot_curves.py` when reading older CSVs; all figures regenerated; four tests added. The
GridNav-v0 curve rose from ~0.84 to ~0.973 as predicted and now sits on SB3's rather than
below it. The upstream report (the `SAME_STEP` × vector `RecordEpisodeStatistics`
interaction looks like a library bug, not a misuse) has **not** been filed.

<a name="vii1-disentangle-the-hazards-configuration"></a>
### VII.1 Disentangle the hazards configuration
**Priority: highest.** Run 8×8 + walls (no hazards) and 8×8 + hazards (no walls) separately,
3 seeds each, and compare against the existing 8×8 and combined numbers. This is the
difference between "our agent struggles with hazards" and "our agent struggles with
*something* in a configuration that changed three variables". **Cost: ~4 runs × 1M steps.**
No new code — the config flags already exist.

<a name="vii2-ppo-lagrangian"></a>
### VII.2 PPO-Lagrangian (constrained RL)
The natural continuation of the hazards work, and the reason cost was kept out of the reward.

*Jargon:*
* **Constrained MDP** — the standard RL problem plus one addition: maximise return **subject
  to** the expected cost staying under a budget. Formally: maximise E[return] s.t. E[cost] ≤ d.
* **Cost budget (d)** — the constraint threshold you choose, e.g. "hit lava in at most 5% of
  episodes". This is a far more natural thing for a human to specify than a lava penalty of
  −1.0 versus a goal reward of +1.0, because it is stated in units you actually care about.
* **Lagrange multiplier (λ)** — a learned scalar that converts the constraint into a penalty.
  The training objective becomes `return − λ · cost`.
* **Dual ascent** — the trick that makes it automatic: λ is itself updated by gradient
  ascent, *increasing* whenever cost exceeds the budget and *decreasing* when it is under.
  The exchange rate between safety and reward is thus **learned rather than hand-tuned** —
  which is the entire point, and precisely what folding cost into reward makes impossible.

Our hazards runs already produce everything this needs: a separate cost signal, a plotted
cost curve, and a baseline showing cost plateauing at 0.33. **Cost: moderate — a new
training loop variant, roughly a day.**

### VII.3 Re-run the GAE ablation on hazards
Per VI.3, the v0 ablation was uninformative. Hazards is where `explained_variance` is 0.37
and advantage quality is the binding constraint, so λ should visibly matter. **Cost: 3 runs
× 1M steps**, config-only.

### VII.4 The `ent_coef` sweep
The second ablation named in the original plan, never run. **Sweep** means training the same
setup repeatedly with one hyperparameter varied — here `ent_coef` ∈ {0, 0.001, 0.01, 0.05}.
Most interesting on hazards, where residual entropy (0.496) suggests exploration is still
actively shaping behaviour at the end of training. **Cost: 4 settings × 3 seeds.**

<a name="vii5-size-agnostic-observations"></a>
### VII.5 Size-agnostic observations
Required to make cross-size generalisation testable at all (VI.1). Two options:

* **CNN (convolutional neural network)** — instead of flattening the grid, keep it 2-D and
  slide small learned filters across it. The key property is **translation equivariance**:
  the same filter detects "goal is two cells north" anywhere on the grid, so the pattern is
  learned once rather than separately for every position. Combined with global pooling, a
  CNN accepts grids of any size.
* **Relative-coordinate features** — hand-build a tiny fixed-size observation such as
  (Δrow, Δcolumn to the goal, plus local obstacle flags). Far simpler and immediately
  size-agnostic, but it discards global layout information, which will hurt once walls
  require routing around them.

**Cost: moderate**, and note it invalidates direct comparison with the existing MLP results —
you would be changing the agent's inputs, not just its hyperparameters.

<a name="vii6-apply-episodecostwrapper"></a>
### VII.6 ~~Apply `EpisodeCostWrapper`~~ DONE
`make_env` now wraps every sub-env with it, so `info["episode_cost"]` is an episode total
rather than the final step's cost and cost logging no longer silently depends on
`hazard_terminates: true`. Three tests, including the one specified here (two hazards,
termination disabled, cost 2.0) and an end-to-end check that the CSV carries the accumulated
value. It is applied unconditionally: on an env that emits no cost it simply reports 0.0.

### VII.7 Deterministic-evaluation curves
Periodically pause training, run N greedy episodes, and log the result as its own series.
Independently of the VII.0 fix, this is the honest way to plot policy quality over time —
and on hazards it would have surfaced the greedy-vs-sampling inversion (IV.4) during
training rather than at write-up time. **Cost: small**, and it improves every future figure.

### VII.8 Continuous action spaces
Currently discrete-only. Supporting continuous actions (a steering angle, a force) unlocks
robotics-flavoured navigation tasks like **PointMaze** (a ball pushed toward a goal in a
maze) and **Pendulum**.

*Jargon:* a **Gaussian policy** outputs the *mean* of a normal distribution per action
dimension, with the spread controlled by a learned **`actor_logstd`** parameter (log
standard deviation — stored as a log so it can be any real number while the actual standard
deviation stays positive). Actions are sampled from `Normal(mean, std)`, and because the
dimensions are treated as independent, log-probabilities and entropies are **summed across
dimensions** (`.sum(1)`). **Cost: ~20 lines in `ppo/core.py`**, with
`ppo_continuous_action.py` from CleanRL as a direct template.

### VII.9 Off-the-shelf comparison environments
Our environment is our own, so "it works on GridNav" is partly a statement about GridNav.
Running the same implementation on a third-party benchmark makes the result far more
credible:

* **MiniGrid** — Farama's standard gridworld suite (empty rooms, four rooms, lava gaps, door-key
  tasks). Needs `pip install minigrid`. Observations are dictionaries, but `envs/adapters.py`
  already flattens foreign observation spaces automatically, so this is close to a config change.
* **Safety-Gymnasium** — the standard benchmark for constrained RL, which emits a separate
  cost signal exactly like ours. The natural pairing with VII.2.

**Cost: low for MiniGrid**, higher for Safety-Gymnasium (heavier dependencies).

---

## Part VIII — Glossary

| term | one-line definition |
|---|---|
| **Ablation** | Removing or changing one component to measure its contribution. (II) |
| **Action space** | The set of legal actions; ours is `Discrete(4)`. (I.1) |
| **Actor** | The network that picks actions — i.e. the policy. (I.1) |
| **`actor_logstd`** | Learned log standard deviation of a Gaussian policy. (VII.8) |
| **Advantage** | How much better an action was than the state's typical outcome. (I.2) |
| **`anneal_lr`** | Decay the learning rate to zero across the run; changes the whole trajectory if the budget changes. (I.3) |
| **`approx_kl`** | Estimated KL divergence per update; healthy ~0.01–0.03. (I.4) |
| **Advantage normalisation** | Rescaling advantages to mean 0 / std 1 per minibatch. (I.3) |
| **Baseline** | The random-policy reference you must beat. (II) |
| **Bias / variance** | Consistently off-target vs scattered; traded against each other by `gae_lambda`. (I.2) |
| **Autoreset (`SAME_STEP` / `NEXT_STEP`)** | When a vectorised env restarts a finished episode; the mode chosen changes what the step data means. (V.3) |
| **Bimodal** | A distribution with two peaks — here, returns clustering near +0.9 or −1.0. (IV.4) |
| **Bootstrapping** | Using your own value estimate to stand in for the unknown future. (I.2) |
| **Ceiling** | The mathematically best achievable result (shortest path). (II) |
| **Clipped surrogate objective** | PPO's core: clip the importance ratio to `[1−ε, 1+ε]` so updates stay small. (I.2) |
| **`clipfrac`** | Fraction of samples where clipping activated; healthy ~0.05–0.3. (I.4) |
| **CNN** | Convolutional network; processes the grid in 2-D, size-agnostic. (VII.5) |
| **Constrained MDP** | Maximise return subject to expected cost ≤ a budget. (VII.2) |
| **Continuous action space** | Actions are real numbers rather than discrete choices. (I.1, VII.8) |
| **Cost** | A safety signal tracked separately from reward. (II) |
| **Cost budget (d)** | The constraint threshold in a constrained MDP. (VII.2) |
| **Critic** | The network predicting future return — i.e. the value function. (I.1) |
| **Deterministic (greedy) policy** | Always take the highest-probability action; how you evaluate. (II) |
| **Discount factor (γ)** | Makes sooner reward worth more; ours 0.99. (I.1) |
| **Dual ascent** | Gradient ascent on the Lagrange multiplier, learning the safety/reward exchange rate. (VII.2) |
| **Entropy** | How undecided a policy is; max `ln 4 ≈ 1.386` for 4 actions. (I.2) |
| **Entropy bonus / `ent_coef`** | Small reward for staying undecided, preventing premature convergence. (I.2) |
| **Episode** | One complete attempt at the task. (I.1) |
| **`episodic_return`** | Total reward per episode — the only metric that directly shows learning. (I.4) |
| **`explained_variance`** | Critic prediction quality; 1 perfect, 0 useless, negative worse than useless. (I.4) |
| **GAE** | Generalized Advantage Estimation; `gae_lambda` dials bias against variance. (I.2) |
| **Gaussian policy** | Continuous-action policy outputting a mean and learned spread. (VII.8) |
| **Gradient clipping / `max_grad_norm`** | Rescale over-large gradients so one bad batch cannot wreck the network. (I.3) |
| **Importance ratio** | New action probability ÷ old action probability. (I.2) |
| **KL divergence** | A measure of distance between two probability distributions. (I.4) |
| **Lagrange multiplier (λ)** | Learned scalar converting a constraint into a reward penalty. (VII.2) |
| **Manhattan distance** | Horizontal + vertical distance; the shortest path when diagonals are illegal. (II) |
| **Minibatch** | A chunk of a rollout used for one gradient step. (I.2) |
| **Mutation testing** | Re-introducing a bug to prove the test actually catches it. (II) |
| **On-policy / off-policy** | Learn only from current-policy data / reuse old data. (I.1) |
| **One-hot plane** | A grid of zeros with a single 1.0 marking a position. (III) |
| **Optimality ratio** | Achieved return ÷ best achievable return from the same start; can go negative when penalties exceed rewards. (Part 0, II, IV.4) |
| **Phantom episode** | A logged episode record with zero length and zero return that never occurred. (V.3) |
| **Oracle** | A known-correct implementation (SB3) used as a comparison. (II) |
| **Orthogonal initialisation** | Structured starting weights; gain 0.01 on the policy head keeps the initial policy near-uniform. (I.3) |
| **Policy (π)** | The strategy mapping observations to actions. (I.1) |
| **PPO** | Proximal Policy Optimization; keeps each update close to the previous policy. (I.2) |
| **PPO-Lagrangian** | PPO extended to satisfy an explicit cost constraint. (VII.2) |
| **Premature convergence / entropy collapse** | Locking onto one strategy too early and stopping exploration. (I.2) |
| **Return** | Total reward over an episode. (I.1) |
| **Reward** | Numeric feedback for a single timestep. (I.1) |
| **Rollout** | A batch of experience collected under the current policy. (I.1) |
| **Seed** | The number initialising all randomness; always run 3+. (II) |
| **SEM** | Standard error of the mean = std ÷ √n; uncertainty in the average. (II) |
| **`SPS`** | Steps per second; throughput only, says nothing about correctness. (I.4) |
| **Stochastic policy** | Outputs action probabilities and samples; how PPO explores. (I.1) |
| **Success rate** | Fraction of episodes reaching the goal — and *only* that. (II, V.1) |
| **Sweep** | Repeated training with one hyperparameter varied. (VII.4) |
| **Termination** | The episode ended by the rules of the task; future reward genuinely zero. (I.1) |
| **Translation equivariance** | A CNN property: a pattern is recognised anywhere on the grid. (VII.5) |
| **Truncation** | The episode was cut off by a time limit; future reward is *not* zero. (I.1) |
| **Update epochs** | How many passes PPO makes over each rollout; ours 4. (I.2) |
| **Value function V(s)** | Predicted total future reward from a state. (I.1) |
| **Value loss / `vf_coef`** | The critic's squared-error training signal and its weight. (I.2) |
| **Zero-shot transfer** | Evaluating on a variant never trained on, with no extra training. (II) |

---

## Part IX — Reproducing everything

```bash
make test                  # 85 tests, ~7 seconds
make cartpole              # the gate: 3 seeds x 500k
make gridnav               # GridNav-v0: 3 seeds x 500k
make sb3                   # the SB3 oracle: 3 seeds
make baseline              # the random-policy reference number
make plot                  # figures/gridnav_ppo_vs_sb3.png
```

The ramp and the ablation (3 seeds each; substitute `--seed 2`, `--seed 3`):

```bash
python -m ppo.train --config configs/gridnav_8x8.yaml            --seed 1
python -m ppo.train --config configs/gridnav_hazards.yaml        --seed 1
python -m ppo.train --config configs/gridnav_moving_goal.yaml    --seed 1   # k=3 (saturated)
python -m ppo.train --config configs/gridnav_moving_goal_fast.yaml --seed 1 # k=1 (informative)
python -m ppo.train --config configs/gridnav_gae1.yaml           --seed 1   # the ablation
```

Evaluation, figures and video:

```bash
# --deterministic is REQUIRED to reproduce this document's tables; it is not the default.
python scripts/eval.py --checkpoint 'runs/<run>/model.pt' --episodes 500 --seed 0 --deterministic
python scripts/eval.py --checkpoint 'runs/<run>/model.pt' --episodes 500 --seed 0 --deterministic --env.goal_move_every 1
python scripts/plot_curves.py --runs 'runs/GridNav-v0__ppo_hazards__*' \
    --labels 'ours (PPO), hazards' --metric cost --out figures/gridnav_hazards_cost.png

make record CKPT='runs/<run>/model.pt'   # mp4
make sheet  CKPT='runs/<run>/model.pt'   # contact sheet PNG
make watch  CKPT='runs/<run>/model.pt'   # ascii rollout in the terminal
```

**A note on `runs/`.** Superseded runs are kept in `runs/archive/` rather than deleted: the
three pre-fix hazards runs, the original 200k SB3 oracle (valid, but at a different step
budget so it cannot share an axis with the 500k runs), and one interrupted run. They are
moved aside because the plotting globs match on directory-name patterns, and a stale
directory would silently add a fourth curve to a three-seed average.

**On watching rather than reading.** `make watch` prints the grid to the terminal each step.
Seeing an agent oscillate between two cells tells you more in ten seconds than any
diagnostic will — and it is the check that no metric in this document can substitute for.
