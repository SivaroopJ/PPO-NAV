"""PPO-Lagrangian training loop. Architecture B of the week-3 continuation.

REFERENCE: Ray, Achiam & Amodei (2019), "Benchmarking Safe Exploration in Deep
Reinforcement Learning" (`openai/safety-starter-agents`); the same formulation is
implemented in OmniSafe. Three pieces beyond PPO:

  1. a COST critic, trained by MSE on discounted cost returns;
  2. a second GAE pass over the cost signal -- deliberately the SAME
     `ppo.buffer.compute_gae`, via a second `RolloutBuffer`, so the estimator is
     the one already unit-tested in `tests/test_gae.py`;
  3. dual ascent on lambda >= 0 against an episodic cost budget.

The surrogate uses the COMBINED advantage

    A = (A_reward - lambda * A_cost) / (1 + lambda)

The division is in the reference and is not cosmetic: without it the effective
policy step size grows with lambda, so the run destabilises exactly when the
constraint starts to bind.

WHAT THIS FILE DOES NOT DO: it does not import from, modify, or shadow anything
in `ppo/train.py`. Vanilla PPO remains reproducible; `git diff ppo/` is
unaffected by this package.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from dataclasses import asdict

from ppo.buffer import RolloutBuffer
from ppo.config import save_config
from ppo.core import explained_variance
from ppo.utils import Logger, make_vector_env, obs_rms_state, setup_runtime
from ppo_lag.config import LagArgs, parse_lag_args
from ppo_lag.core import LagrangianActorCritic


def train(args: LagArgs) -> Path:
    device = setup_runtime(args)
    run_dir = Path("runs") / f"{args.run_name}__lag__{int(time.time())}"
    logger = Logger(args, run_dir)

    envs = make_vector_env(args, run_dir.name)
    obs_shape = envs.single_observation_space.shape
    continuous = isinstance(envs.single_action_space, gym.spaces.Box)
    n_actions = (
        int(envs.single_action_space.shape[0]) if continuous
        else int(envs.single_action_space.n)
    )

    agent = LagrangianActorCritic(
        int(np.prod(obs_shape)), n_actions, continuous=continuous
    ).to(device)

    if args.init_from:
        # Actor + task critic come from BC. The COST critic stays fresh: a BC
        # checkpoint contains no information about the value of future cost.
        agent.load_bc(args.init_from)
        from ppo.utils import _normalize_obs_wrappers

        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        rms = ckpt.get("obs_rms")
        rms = rms[0] if isinstance(rms, list) and rms else rms
        wrappers = _normalize_obs_wrappers(envs)
        if rms is not None and wrappers:
            shared = wrappers[0].obs_rms
            shared.mean = np.asarray(rms["mean"], np.float64).copy()
            shared.var = np.asarray(rms["var"], np.float64).copy()
            shared.count = float(rms["count"])
        elif rms is None and wrappers:
            raise ValueError(
                f"{args.init_from} carries no obs_rms but this run normalises "
                f"observations; the pretrained weights would see a different scale"
            )
        print(f"initialised actor+task-critic from {args.init_from} (cost critic fresh)")

    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    lam = float(args.lambda_init)

    # `action_dtype` is NOT optional here. RolloutBuffer defaults it to
    # torch.long, which silently truncates every continuous action to an integer
    # -- PointMaze actions live in [-1, 1], so they collapse to -1/0/1 (mostly 0).
    # The stored log-prob then describes the sampled action while the stored
    # action is the truncated one, so exp(new_logp - old_logp) is not 1 at
    # initialisation and the PPO ratio is meaningless. Measured before the fix:
    # ratio mean 2.57, range 0.0002-62.7, approx_kl ~5 in the FIRST update.
    # `tests/test_ppo_lagrangian.py::test_ratio_is_exactly_one_before_any_gradient_step`
    # pins this.
    common = dict(
        num_steps=args.num_steps, num_envs=args.num_envs,
        obs_shape=obs_shape, action_shape=envs.single_action_space.shape,
        device=device,
        action_dtype=torch.float32 if continuous else torch.long,
    )
    buf_r = RolloutBuffer(**common)          # task reward
    buf_c = RolloutBuffer(**common)          # constraint cost, same estimator
    rng = np.random.default_rng(args.seed)

    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
    next_done = torch.zeros(args.num_envs, device=device)
    global_step = 0
    ep_costs: list[float] = []
    # Per-env running cost, accumulated HERE rather than read from
    # infos["episode_cost"]. The vector wrapper's aggregation of that key was
    # not reaching this loop (lambda stayed pinned at 0 while per-step cost was
    # clearly nonzero), and the dual update is driven by episodic cost, so a
    # silently-zero signal would have disabled the entire Lagrangian.
    running_cost = np.zeros(args.num_envs, dtype=np.float64)
    lag_writer = None
    lag_f = None

    for iteration in range(1, args.num_iterations + 1):
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate

        for step in range(args.num_steps):
            global_step += args.num_envs
            done_before = next_done.clone()
            with torch.no_grad():
                action, logprob, _ent, value = agent.get_action_and_value(next_obs)
                cost_value = agent.get_cost_value(next_obs)

            obs_np, reward, term, trunc, infos = envs.step(action.cpu().numpy())
            # TASK REWARD AND CONSTRAINT COST STAY SEPARATE. `info["cost"]` is
            # never folded into `reward` anywhere in this loop -- that separation
            # is what makes the Lagrangian meaningful and the comparison to
            # vanilla PPO honest.
            cost = np.asarray(
                [float(c) for c in infos.get("cost", np.zeros(args.num_envs))],
                dtype=np.float32,
            ) if "cost" in infos else np.zeros(args.num_envs, dtype=np.float32)

            buf_r.add(step, obs=next_obs, action=action, logprob=logprob,
                      reward=torch.as_tensor(reward, dtype=torch.float32, device=device),
                      done=done_before, value=value.flatten())
            buf_c.add(step, obs=next_obs, action=action, logprob=logprob,
                      reward=torch.as_tensor(cost, dtype=torch.float32, device=device),
                      done=done_before, value=cost_value.flatten())

            done = np.logical_or(term, trunc)
            next_obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
            next_done = torch.as_tensor(done, dtype=torch.float32, device=device)
            logger.log_step_infos(infos, global_step)
            running_cost += cost
            if done.any():
                ep_costs.extend(running_cost[done].tolist())
                running_cost[done] = 0.0

        with torch.no_grad():
            buf_r.compute_returns_and_advantages(
                agent.get_value(next_obs).reshape(-1), next_done,
                args.gamma, args.gae_lambda)
            buf_c.compute_returns_and_advantages(
                agent.get_cost_value(next_obs).reshape(-1), next_done,
                args.cost_gamma, args.cost_gae_lambda)

        # ---- DUAL ASCENT on lambda, once per iteration -----------------------
        # Driven by the MEASURED episodic cost, not the per-step cost: the budget
        # `cost_limit` is an episode-level quantity.
        j_c = float(np.mean(ep_costs)) if ep_costs else 0.0
        lam = float(np.clip(lam + args.lambda_lr * (j_c - args.cost_limit),
                            0.0, args.lambda_max))
        ep_costs.clear()

        # ---- minibatching -------------------------------------------------
        # Done here rather than through `RolloutBuffer.minibatches`, which does
        # not expose its permutation -- and two buffers must be indexed by the
        # SAME permutation or each transition's task and cost advantages come
        # from different samples. The scheme is identical to the buffer's: one
        # fresh permutation per epoch, sliced into contiguous chunks, every
        # sample in exactly one minibatch. `tests/test_ppo_lagrangian.py` pins
        # that it is an exact partition.
        def flat(buf):
            return (buf.obs.reshape((-1,) + buf.obs.shape[2:]),
                    buf.actions.reshape((-1,) + buf.actions.shape[2:]),
                    buf.logprobs.reshape(-1), buf.advantages.reshape(-1),
                    buf.returns.reshape(-1))

        f_obs, f_act, f_logp, f_adv_r, f_ret_r = flat(buf_r)
        _o, _a, _l, f_adv_c, f_ret_c = flat(buf_c)
        batch_size = args.num_steps * args.num_envs
        mb_size = batch_size // args.num_minibatches

        clipfracs, stats = [], {}
        for _epoch in range(args.update_epochs):
            perm = rng.permutation(batch_size)
            for start in range(0, batch_size, mb_size):
                mb = perm[start:start + mb_size]
                _a2, newlogp, entropy, newvalue = agent.get_action_and_value(
                    f_obs[mb], f_act[mb])
                logratio = newlogp - f_logp[mb]
                ratio = logratio.exp()
                if os.environ.get("PPO_LAG_DEBUG_RATIO") and iteration == 1 and _epoch == 0 and start == 0:
                    print(f"[DEBUG] first minibatch of first epoch: "
                          f"ratio mean={ratio.mean():.6f} min={ratio.min():.6f} "
                          f"max={ratio.max():.6f}  |logratio|max={logratio.abs().max():.6f}",
                          flush=True)
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs.append(
                        ((ratio - 1.0).abs() > args.clip_coef).float().mean().item())

                # COMBINED ADVANTAGE. Sign convention: cost advantage is
                # SUBTRACTED, so a transition that raises expected cost is made
                # less likely. lambda = 0 recovers vanilla PPO's objective
                # exactly, which is what makes the two comparable.
                adv = f_adv_r[mb] - lam * f_adv_c[mb]
                if args.normalize_lagrangian:
                    adv = adv / (1.0 + lam)
                if args.norm_adv:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                pg = torch.max(-adv * ratio,
                               -adv * torch.clamp(ratio, 1 - args.clip_coef,
                                                  1 + args.clip_coef)).mean()
                v_loss = 0.5 * ((newvalue.view(-1) - f_ret_r[mb]) ** 2).mean()
                cv_loss = 0.5 * ((agent.get_cost_value(f_obs[mb]).view(-1)
                                  - f_ret_c[mb]) ** 2).mean()

                loss = (pg - args.ent_coef * entropy.mean()
                        + args.vf_coef * v_loss + args.cost_vf_coef * cv_loss)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()
                stats = dict(pg=float(pg.detach()), v=float(v_loss.detach()),
                             cv=float(cv_loss.detach()),
                             ent=float(entropy.mean().detach()), kl=float(approx_kl))

        # The standard PPO scalars go through the SHARED Logger, so
        # `updates.csv` has the same columns as a vanilla-PPO run and the two are
        # directly comparable. `lr` is the key Logger's CSV expects.
        logger.log_update(
            global_step, iteration,
            lr=optimizer.param_groups[0]["lr"],
            policy_loss=stats.get("pg", 0.0), value_loss=stats.get("v", 0.0),
            entropy=stats.get("ent", 0.0), approx_kl=stats.get("kl", 0.0),
            clipfrac=float(np.mean(clipfracs)) if clipfracs else 0.0,
            explained_variance=explained_variance(
                buf_r.values.cpu().numpy().ravel(),
                buf_r.returns.cpu().numpy().ravel()),
        )

        # Lagrangian-specific series in their OWN file, so nothing about the
        # shared Logger contract changes. Section 19 of the brief asks for every
        # one of these; lambda dynamics in particular must not be hidden.
        lag_row = {
            "global_step": global_step, "iteration": iteration,
            "lambda": lam, "episodic_cost": j_c, "cost_limit": args.cost_limit,
            "cost_value_loss": stats.get("cv", 0.0),
            "task_adv_mean": float(buf_r.advantages.mean()),
            "task_adv_std": float(buf_r.advantages.std()),
            "cost_adv_mean": float(buf_c.advantages.mean()),
            "cost_adv_std": float(buf_c.advantages.std()),
            "cost_explained_variance": explained_variance(
                buf_c.values.cpu().numpy().ravel(),
                buf_c.returns.cpu().numpy().ravel()),
            "policy_entropy": stats.get("ent", 0.0),
            "approx_kl": stats.get("kl", 0.0),
        }
        if lag_writer is None:
            lag_f = open(run_dir / "lagrangian.csv", "w", newline="")
            lag_writer = __import__("csv").DictWriter(lag_f, fieldnames=list(lag_row))
            lag_writer.writeheader()
        lag_writer.writerow(lag_row)
        lag_f.flush()
        for k, v in lag_row.items():
            if k not in ("global_step", "iteration"):
                logger.writer.add_scalar(f"lagrangian/{k}", v, global_step)

    if args.save_model:
        # Saved in the ActorCritic shape so `scripts/eval.py` and vanilla PPO's
        # `--init_from` can both read it; the cost critic rides alongside.
        torch.save(
            {"state_dict": agent.bc_compatible_state_dict(),
             "cost_critic": agent.cost_critic.state_dict(),
             # asdict(), NOT vars(): vars() is shallow, so nested dataclasses
             # (cconstraint, env) survive as objects and `scripts/eval.py` then
             # raises "argument after ** must be a mapping" when it tries to
             # rebuild them. Vanilla PPO's save_checkpoint uses asdict for this
             # reason; matching it keeps the checkpoint readable by eval.py,
             # scripts/record.py and vanilla PPO's --init_from alike.
             "args": asdict(args),
             "global_step": global_step, "obs_rms": obs_rms_state(envs),
             "lambda": lam},
            run_dir / "model.pt",
        )
    if lag_f is not None:
        lag_f.close()
    save_config(args, run_dir / "config.yaml")
    logger.close()
    envs.close()
    print(f"done: {run_dir}  (lambda={lam:.4f})")
    return run_dir


if __name__ == "__main__":
    train(parse_lag_args())
