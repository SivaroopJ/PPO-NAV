"""Rollout storage and GAE.  >>> YOU IMPLEMENT THIS FILE <<<

Reference: ~/projects/cleanrl/cleanrl/ppo.py @ fe8d8a0
Maps to ppo.py:171-176 (allocation), 194-207 (collection), 218-231 (GAE),
234-248 (flatten + minibatch).

DELIBERATE DIVERGENCES FROM CLEANRL:
  1. AutoresetMode.SAME_STEP is passed to SyncVectorEnv (ppo/utils.py).
  2. Truncation IS bootstrapped -> `add_truncation_bootstrap`, which has no
     cleanrl equivalent.
  3. Episode logging reads the vector wrapper's infos["episode"].

This is the highest-risk math in the project. `compute_gae` is a free function
precisely so it can be unit-tested without constructing anything:

    pytest tests/test_gae.py

Do that before you write train.py. A GAE bug does not crash; it just makes
learning quietly worse, and you will blame everything else first.
"""

from __future__ import annotations

import numpy as np
import torch


def compute_gae(
    rewards: torch.Tensor,      # (T, N)
    values: torch.Tensor,       # (T, N)
    dones: torch.Tensor,        # (T, N) float 0/1
    last_value: torch.Tensor,   # (N,)   V(s_T), the bootstrap
    last_done: torch.Tensor,    # (N,)   float 0/1
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalised Advantage Estimation. cleanrl ppo.py:218-231.

    Returns (advantages, returns), both (T, N). `returns = advantages + values`.

    Backward recursion (GAE paper eq. 11-16):

        for t = T-1 ... 0:
            nextnonterminal = 1 - dones[t+1]     (or 1 - last_done at t == T-1)
            nextvalues      = values[t+1]        (or last_value  at t == T-1)
            delta = rewards[t] + gamma * nextvalues * nextnonterminal - values[t]
            adv[t] = delta + gamma * gae_lambda * nextnonterminal * adv[t+1]

    THE INDEXING TRAP
    -----------------
    `dones[t]` answers "is s_t the FIRST state of a new episode?", because the
    collection loop stores `dones[step] = next_done` BEFORE stepping
    (cleanrl ppo.py:195). So the mask that cuts the bootstrap out of step t is
    `dones[t+1]`, NOT `dones[t]`.

    Getting this wrong does not crash and does not even show up on every input:
    tests/test_gae.py Case A passes with either indexing, and Case B fails only
    with the wrong one. That asymmetry is exactly why both cases exist.

    Truncation is NOT handled here — see RolloutBuffer.add_truncation_bootstrap.
    """
    raise NotImplementedError("buffer.py step 1: see cleanrl ppo.py:218-231")


class RolloutBuffer:
    """Pre-allocated on-policy storage. cleanrl ppo.py:171-176.

    Every tensor is (num_steps, num_envs, ...) — step-major, so that
    `.reshape(-1, ...)` flattens in (step, env) order, which is the order the
    update loop assumes (cleanrl ppo.py:234-239).

    Pre-allocating rather than appending to lists is not premature optimisation:
    it fixes the shapes up front, so a shape bug fails at step 0 instead of
    silently broadcasting later.
    """

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        obs_shape: tuple[int, ...],
        action_shape: tuple[int, ...],
        device: torch.device,
    ) -> None:
        """Allocate obs, actions, logprobs, rewards, dones, values.
        cleanrl ppo.py:171-176."""
        raise NotImplementedError("buffer.py step 2: see cleanrl ppo.py:171-176")

    def add(
        self,
        step: int,
        obs: torch.Tensor,
        action: torch.Tensor,
        logprob: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        """Store one vectorised timestep. cleanrl ppo.py:194-202 + 207.

        Note the ordering in the reference: obs[step] and dones[step] are the
        state BEFORE the action, while rewards[step] is the result of taking it.
        """
        raise NotImplementedError("buffer.py step 3: see cleanrl ppo.py:194-207")

    def add_truncation_bootstrap(
        self,
        step: int,
        env_idx: np.ndarray,
        final_values: torch.Tensor,
        gamma: float,
    ) -> None:
        """DIVERGENCE FROM CLEANRL — there is no equivalent upstream.

        For sub-envs that were TRUNCATED but NOT TERMINATED, the episode did not
        actually end; it was cut off by a step limit. The value of the discarded
        future has to be injected, or the agent learns that running out of time
        is as bad as failing.

        The trick (the same one SB3 uses) is to fold it into the reward:

            rewards[step, env_idx] += gamma * V(final_obs[env_idx])

        so the generic GAE loop — which zeroes the bootstrap wherever
        done = terminated OR truncated — needs no special case at all.

        PLAN.md calls getting this wrong "the #1 silent bug for goal-reaching
        tasks with step limits". It is, and GridNav-v0 truncates constantly:
        max_steps is 4*size, and a random policy only reaches the goal ~34% of
        the time.

        tests/test_gae.py Case G covers this, including the negative case that a
        genuine TERMINATION must leave the reward untouched.
        """
        raise NotImplementedError("buffer.py step 4: no cleanrl equivalent")

    def compute_returns_and_advantages(
        self,
        last_value: torch.Tensor,
        last_done: torch.Tensor,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        """Thin wrapper: call compute_gae and store self.advantages / self.returns."""
        raise NotImplementedError("buffer.py step 5: delegate to compute_gae")

    def minibatches(self, num_minibatches: int, rng: np.random.Generator):
        """Yield dicts of flattened minibatch tensors. cleanrl ppo.py:234-248.

        Flatten once (ppo.py:234-239), then shuffle a permutation of
        arange(batch_size) and slice it into contiguous chunks.

        Guarantee that must hold, and that tests/test_buffer.py checks: over one
        epoch every sample appears in exactly one minibatch. Sampling with
        replacement instead would silently reweight the data.

        Suggested keys: obs, actions, logprobs, advantages, returns, values.
        """
        raise NotImplementedError("buffer.py step 6: see cleanrl ppo.py:234-248")
