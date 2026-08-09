# `reference/` — the known-good baseline

`ppo_cleanrl_ref.py` is **vendored from** `~/projects/cleanrl/cleanrl/ppo.py` at commit
`fe8d8a03c41a7ef5b523e2e354bd01c363e786bb` (branch `master`), with exactly three patches.
`gym13.patch` is the `diff -u` against the pristine upstream file, so provenance is auditable.

The upstream checkout at `~/projects/cleanrl` is **never modified**.

## Why this file exists

Two jobs:

1. **A known-good baseline on this machine.** Before trusting your own PPO, you need one run
   you are certain is correct. Without it, a failure is ambiguous between "my PPO is wrong"
   and "something about this machine is wrong."
2. **A line-by-line diff target.** Every block in `ppo/` names the cleanrl lines it maps to.
   When your agent doesn't learn, `diff` is the fastest debugging tool you have — but only
   because everything outside the three `PATCH(gym1.3)` markers is byte-identical to upstream.

**Do not add features to this file.** If you want to change something, change it in `ppo/`.

## Why it needed patching at all

CleanRL pins **gymnasium 0.29.1** (`cleanrl/pyproject.toml`). This project's venv has
**gymnasium 1.3.0**, and 1.0 made two breaking changes to the vector API.

### Patch 1 — `from gymnasium.vector import AutoresetMode`

Supporting import for patch 2.

### Patch 2 — `autoreset_mode=AutoresetMode.SAME_STEP`

Gymnasium 1.0 changed the default vector autoreset from same-step to **`NEXT_STEP`**. Under
`NEXT_STEP`, when an env terminates at step *t*, step *t+1* returns the reset observation with
`reward=0, terminated=False` — a **transition that never happened**. cleanrl's loop stores it
as real data.

Demonstrated on a toy env (3-step episode, reward 1/step, obs = t):

```
NEXT_STEP:  i=2  obs=2.0  rew=1.0  term=1
            i=3  obs=3.0  rew=0.0  term=0   <-- fake: terminal obs, no reward
SAME_STEP:  i=2  obs=2.0  rew=1.0  term=1   final_obs=[3.0]
            i=3  obs=0.0  rew=1.0  term=0   <-- clean, next episode starts
```

The fake transition teaches the critic `V(terminal) ≈ γ·V(start)` instead of ~0. On CartPole
(500-step episodes) that is 0.2% of the data and mostly survivable. On `GridNav-v0`
(`max_episode_steps = 4*size = 20`) it is **5%**, and it corrupts the value estimate at exactly
the goal states the task is about.

`SAME_STEP` restores 0.29 semantics and additionally supplies `infos["final_obs"]`, which is
what makes correct truncation bootstrapping possible in `ppo/buffer.py`.

### Patch 3 — the episode-logging block

**This is the one that already cost you a day.** In 0.29, `infos["final_info"]` was a *list of
dicts*. In 1.3 it is a *dict of arrays*, one level deeper, with per-key boolean masks. The
original block therefore never fires, and the run logs **no `charts/episodic_return` at all** —
silently. Losses, learning rate and SPS still appear, so the run *looks* fine in TensorBoard.

The Saturday CartPole run at
`~/projects/cleanrl/cleanrl/runs/CartPole-v1__ppo__1__1786188240/` has exactly this signature:

```
tags: ['charts/learning_rate', 'losses/value_loss', 'losses/policy_loss', 'losses/entropy',
       'losses/old_approx_kl', 'losses/approx_kl', 'losses/clipfrac',
       'losses/explained_variance', 'charts/SPS']
        ^ no charts/episodic_return, no charts/episodic_length
```

**Losses in RL are meaningless** — policy loss goes to ~0 whether you are learning or not. The
one chart that mattered was the one that was missing.

## Reproducing the baseline

```bash
make ref        # 500k steps, CPU, ~4 min
make check-ref  # asserts charts/episodic_return EXISTS and ends >= 450
```

`make check-ref` is the assertion whose absence caused the silent failure. Run it after any
`gymnasium` upgrade. `tests/test_vector_api.py` pins the same contract at the unit level.

## Measured on this machine — and a correction to `PLAN.md`'s gate

`PLAN.md` sets the hard gate at *"~500 mean return in ≤150k steps"*. **That target is not
reachable with these hyperparameters**, and the evidence is this reference implementation,
which is known-correct:

| run | steps | mean episodic_return over last 10% |
|---|---|---|
| reference, `num_envs=4` (cleanrl default) | 150k | **315** |
| reference, `num_envs=8` (PLAN.md's value) | 150k | **273** |
| reference, `num_envs=4` | **500k** (cleanrl's documented default) | **490–499** |
| SB3 PPO, cleanrl-equivalent hyperparameters, final eval over 30 eps | 150k | **402 ± 104** |

Two independent implementations agree, so this is a property of the hyperparameters, not a bug.
The cause is visible in the diagnostics: at 150k with `batch=512` there are only 292 iterations
(146 at `num_envs=8`), and `anneal_lr` drives the learning rate to zero across whatever budget
you give it — so a short run spends most of its life at a near-zero LR. `clipfrac` peaks at
0.03 and `approx_kl` at 0.004, both far below the 0.05–0.3 / 0.01–0.03 healthy bands in
`PLAN.md`'s own debugging checklist. The updates are simply tiny.

**Use 500k steps and a ≥450 threshold for the gate** (`configs/cartpole.yaml`). It matches
cleanrl's documented result and costs ~4 minutes on CPU. `make ref-fast` runs 150k for quick
iteration, but do not judge correctness by it — a correct implementation scores ~315 there, and
mistaking that for failure would send you debugging working code.

## Deliberate divergences in your `ppo/`

Your implementation intentionally differs from this reference in three ways. When you diff,
these are **expected** — do not "fix" them back:

| # | Divergence | Why |
|---|---|---|
| 1 | Vector `RecordEpisodeStatistics` instead of per-env | Gives a clean top-level `infos["episode"]` + `infos["_episode"]` mask, instead of digging through `final_info`. Do not stack both wrappers or `episode` appears twice. |
| 2 | **Truncation is bootstrapped** (`bootstrap_on_truncation=True`) | cleanrl does *not* — it sets `next_done = terminations OR truncations` and zeroes the bootstrap on both, treating a time-limit cutoff as if the world ended. Fine for CartPole; wrong for GridNav, where truncation is the *common* episode ending. SB3 bootstraps too, which is what makes it a fair oracle. |
| 3 | Modular split across `core.py` / `buffer.py` / `train.py` | cleanrl is deliberately single-file. Your split is what makes `compute_gae` unit-testable in isolation (`tests/test_gae.py`). |
