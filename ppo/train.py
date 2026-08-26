"""PPO training loop.  >>> YOU IMPLEMENT THE MARKED SECTIONS <<<

    python -m ppo.train --config configs/cartpole.yaml --seed 1

Reference: ~/projects/cleanrl/cleanrl/ppo.py @ fe8d8a0
A working, gymnasium-1.3-patched copy is at reference/ppo_cleanrl_ref.py.
Maps to ppo.py:129-215 (setup + rollout) and 241-309 (update + logging).

DELIBERATE DIVERGENCES FROM CLEANRL (do not "fix" these to match):
  1. AutoresetMode.SAME_STEP is passed to SyncVectorEnv (ppo/utils.py).
  2. Truncation IS bootstrapped; cleanrl sets next_done = terminated OR
     truncated and zeroes the bootstrap on both.
  3. Episode logging reads the vector wrapper's infos["episode"] rather than
     iterating infos["final_info"] — the cleanrl pattern silently logs NOTHING
     on gymnasium 1.3. See reference/README.md.

The scaffolding (config, env construction, logging, checkpointing) is done. The
three TODO blocks below are the algorithm. Work through them in order; the
whole loop is about 60 lines.
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ppo.buffer import RolloutBuffer
from ppo.config import Args, parse_args
from ppo.core import ActorCritic, explained_variance
from ppo.utils import (
    Logger,
    make_vector_env,
    load_init_checkpoint,
    obs_rms_state,
    save_checkpoint,
    setup_runtime,
)


def train(args: Args) -> Path:
    device = setup_runtime(args)
    run_dir = Path("runs") / f"{args.run_name}__{int(__import__('time').time())}"
    logger = Logger(args, run_dir)

    envs = make_vector_env(args, run_dir.name)
    obs_shape = envs.single_observation_space.shape
    # Discrete -> `n` categories; Box -> `shape[0]` means for a Gaussian policy.
    continuous = isinstance(envs.single_action_space, gym.spaces.Box)
    n_actions = (
        int(envs.single_action_space.shape[0])
        if continuous
        else int(envs.single_action_space.n)
    )

    agent = ActorCritic(int(np.prod(obs_shape)), n_actions, continuous=continuous).to(device)
    # eps=1e-5, NOT torch's 1e-8 default. Detail #3 of the 37 -- it matters.
    # WEEK 3 PHASE 3, the only PPO-side addition. Off by default (`init_from`
    # defaults to ""), so the untouched path is byte-identical to before.
    if args.init_from:
        load_init_checkpoint(agent, envs, args.init_from)
        print(f"initialised policy from {args.init_from}")

    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    buffer = RolloutBuffer(
        args.num_steps,
        args.num_envs,
        obs_shape,
        envs.single_action_space.shape,
        device,
        action_dtype=torch.float32 if continuous else torch.long,
    )
    rng = np.random.default_rng(args.seed)

    global_step = 0
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
    next_done = torch.zeros(args.num_envs, device=device)

    for iteration in range(1, args.num_iterations + 1):
        if args.anneal_lr:
            # cleanrl ppo.py:180-183. Linear decay to zero over the WHOLE run,
            # which is why a short run spends most of its life at a tiny LR.
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate

        # ==================================================================
        # TODO(you) BLOCK 1 — rollout collection.  cleanrl ppo.py:185-215
        # ==================================================================
        for step in range(args.num_steps):
            global_step += args.num_envs
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                
            done_before_step = next_done.clone()

            next_obs_np, reward, terminations, truncations, infos = envs.step(
                action.cpu().numpy()
            )

            next_done_np = np.logical_or(terminations, truncations)

            buffer.add(
                step,
                obs=next_obs,
                action=action,
                logprob=logprob,
                reward=torch.as_tensor(
                    reward,
                    dtype=torch.float32,
                    device=device,
                ).view(-1),
                done=done_before_step,
                value=value.flatten()
            )

            if args.bootstrap_on_truncation:
                trunc_only = np.logical_and(
                    truncations,
                    ~terminations,
                )

                idx = np.nonzero(trunc_only)[0]

                if idx.size:
                    assert infos["_final_obs"][idx].all()

                    final_obs = np.stack(
                        [
                            np.asarray(infos["final_obs"][i], dtype=np.float32)
                            for i in idx
                        ]
                    )
                
                    with torch.no_grad():
                        final_values = agent.get_value(
                            torch.as_tensor(
                                final_obs,
                                dtype=torch.float32,
                                device=device,
                            )
                        ).flatten()
                    
                    buffer.add_truncation_bootstrap(
                        step,
                        idx,
                        final_values,
                        args.gamma,
                    )
            next_obs = torch.as_tensor(
                next_obs_np,
                dtype=torch.float32,
                device=device,
            )

            next_done = torch.as_tensor(
                next_done_np,
                dtype=torch.float32,
                device=device,
            )

            logger.log_step_infos(infos, global_step)

                
            #  a. with torch.no_grad(): action, logprob, _, value =
            #       agent.get_action_and_value(next_obs)
            #  b. step the envs; next_done = terminations OR truncations
            #  c. buffer.add(step, obs=next_obs, ..., done=next_done_BEFORE_stepping)
            #     Careful: obs[step]/dones[step] are the state BEFORE the action.
            #  d. truncation bootstrap (DIVERGENCE — no cleanrl equivalent):
            #
            #       if args.bootstrap_on_truncation:
            #           trunc_only = np.logical_and(truncations, ~terminations)
            #           idx = np.nonzero(trunc_only)[0]
            #           if idx.size:
            #               fo = np.stack([np.asarray(infos["final_obs"][i], np.float32)
            #                              for i in idx])
            #               with torch.no_grad():
            #                   v_fin = agent.get_value(
            #                       torch.as_tensor(fo, device=device)).flatten()
            #               buffer.add_truncation_bootstrap(step, idx, v_fin, args.gamma)
            #
            #     infos["final_obs"] exists ONLY under SAME_STEP, is dtype=object,
            #     and entry i is valid only where infos["_final_obs"][i] is True.
            #     While debugging, assert infos["_final_obs"][idx].all().
            #  e. logger.log_step_infos(infos, global_step)
           # raise NotImplementedError("train.py block 1: rollout — cleanrl ppo.py:185-215")

        # ==================================================================
        # TODO(you) BLOCK 2 — bootstrap + GAE.  cleanrl ppo.py:217-231
        # ==================================================================
        with torch.no_grad():
            last_value = agent.get_value(next_obs).reshape(-1)

        buffer.compute_returns_and_advantages(
            last_value,
            next_done,
            args.gamma,
            args.gae_lambda,
        )
        #   with torch.no_grad():
        #       last_value = agent.get_value(next_obs).reshape(-1)
        #   buffer.compute_returns_and_advantages(
        #       last_value, next_done, args.gamma, args.gae_lambda)
        #raise NotImplementedError("train.py block 2: GAE — cleanrl ppo.py:217-231")

        # ==================================================================
        # TODO(you) BLOCK 3 — the update.  cleanrl ppo.py:233-293
        # ==================================================================
        clipfracs: list[float] = []
        for epoch in range(args.update_epochs):
            for mb in buffer.minibatches(args.num_minibatches, rng):
                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    mb["obs"],
                    # Discrete indexes a Categorical and must be long; a
                    # continuous action is already float and must NOT be cast.
                    mb["actions"] if continuous else mb["actions"].long(),
                )

                logratio = newlogprob - mb["logprobs"]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio-1) - logratio).mean()

                    clipfracs.append(
                        ((ratio - 1.0).abs() > args.clip_coef)
                        .float()
                        .mean()
                        .item()
                    )

                mb_advantages = mb["advantages"]
                    
                if args.norm_adv:
                    mb_advantages = (
                        (mb_advantages - mb_advantages.mean())
                        / (mb_advantages.std() + 1e-8)
                    )

                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(
                    ratio,
                    1 - args.clip_coef,
                    1 + args.clip_coef,
                )

                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                newvalue = newvalue.view(-1)

                if args.clip_vloss:
                    v_loss_unclipped = (
                        newvalue - mb["returns"]
                    ) ** 2

                    v_clipped = mb["values"] + torch.clamp(
                        newvalue - mb["values"],
                        -args.clip_coef,
                        args.clip_coef,
                    )

                    v_loss_clipped = (
                        v_clipped - mb["returns"]
                    ) ** 2

                    v_loss_max = torch.max(
                        v_loss_clipped,
                        v_loss_unclipped
                    )

                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * (
                        (newvalue - mb["returns"]) **2
                    ).mean()

                entropy_loss = entropy.mean()

                loss = (
                    pg_loss
                    - args.ent_coef * entropy_loss
                    + args.vf_coef * v_loss
                )

                optimizer.zero_grad()
                loss.backward()

                nn.utils.clip_grad_norm_(
                    agent.parameters(),
                    args.max_grad_norm,
                )

                optimizer.step()
                #  - re-evaluate: _, newlogprob, entropy, newvalue =
                #        agent.get_action_and_value(mb["obs"], mb["actions"].long())
                #  - logratio = newlogprob - mb["logprobs"];  ratio = logratio.exp()
                #  - with torch.no_grad(): approx_kl = ((ratio - 1) - logratio).mean()
                #        (http://joschu.net/blog/kl-approx.html — the k3 estimator;
                #         it is lower-variance and always >= 0, unlike -logratio)
                #    clipfracs.append(((ratio - 1).abs() > args.clip_coef).float().mean().item())
                #  - if args.norm_adv: normalise advantages PER MINIBATCH
                #  - pg_loss = max(-A*ratio, -A*clamp(ratio, 1-eps, 1+eps)).mean()
                #  - value loss, clipped if args.clip_vloss (ppo.py:271-282)
                #  - loss = pg_loss - args.ent_coef * entropy.mean()
                #                   + args.vf_coef * v_loss
                #    ^ the entropy SIGN is the classic bug: entropy is a bonus,
                #      so it is SUBTRACTED from the loss. Flip it and the policy
                #      collapses to determinism in a few thousand steps.
                #  - zero_grad, backward, clip_grad_norm_(agent.parameters(),
                #      args.max_grad_norm), step
                #raise NotImplementedError("train.py block 3: update — cleanrl ppo.py:233-293")

            if args.target_kl is not None and approx_kl > args.target_kl:  # noqa: F821
                break

        ev = explained_variance(
            buffer.values.reshape(-1).cpu().numpy(), buffer.returns.reshape(-1).cpu().numpy()
        )
        logger.log_update(
            global_step, iteration,
            lr=optimizer.param_groups[0]["lr"],
            policy_loss=pg_loss.item(),        # noqa: F821
            value_loss=v_loss.item(),          # noqa: F821
            entropy=entropy.mean().item(),     # noqa: F821
            approx_kl=approx_kl.item(),        # noqa: F821
            clipfrac=float(np.mean(clipfracs)),
            explained_variance=ev,
        )

    if args.save_model:
        save_checkpoint(
            run_dir / "model.pt", agent, args, global_step, obs_rms=obs_rms_state(envs)
        )
    envs.close()
    logger.close()
    print(f"done: {run_dir}  ({logger.n_episodes} episodes)")
    return run_dir


if __name__ == "__main__":
    train(parse_args())
