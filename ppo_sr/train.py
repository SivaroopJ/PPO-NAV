"""PPO + Sibling Rivalry, and the three reward baselines it is compared against.

CONTRACT
--------
This is a SEPARATE algorithm, not a modification of `ppo/`. It imports `compute_gae`,
`Logger`, `make_env`, `obs_rms_state`, `setup_runtime`, `explained_variance` and
`save_config` from `ppo/` and never writes to any of them. The PPO update below (block 3)
is a VERBATIM copy of `ppo/train.py`'s: same clipped surrogate, same k3 approx-KL, same
per-minibatch advantage normalisation, same clipped value loss, same entropy sign, same
gradient clipping, same `target_kl` early break. `ppo_sr` never imports `ppo.train`, and
`tests/test_ppo_sr.py` asserts both facts.

ALL FOUR ARMS RUN THROUGH THIS ONE LOOP. `args.sr.reward_mode` is the only thing that
changes between them -- the environment, the collector, the network, the optimiser, the
GAE and the update are shared code, executed identically. That is what makes the
comparison in PPO_SR.md section 7 mean anything.

THREE DIVERGENCES FROM `ppo/train.py`, EACH FORCED
--------------------------------------------------
1. EPISODIC, PAIRED COLLECTION instead of fixed-length segments. SR's reward is a
   function of the terminal state and of a SIBLING episode; neither exists inside a
   truncated segment. See `ppo_sr/collect.py`.
2. THE LEARNING-RATE ANNEAL IS DRIVEN BY `global_step`, not by the iteration index.
   `ppo/train.py` uses `1 - (iteration-1)/num_iterations`, which is exact only when every
   iteration contributes the same `batch_size`. Here the batch varies -- episodes have
   different lengths and SR's acceptance rule discards some of them -- so an
   iteration-indexed anneal would reach zero at the wrong time. CLAUDE.md already records
   what that class of bug looks like: "a correct implementation scores ~315 at 150k; do
   not mistake that for failure".
3. NO `RolloutBuffer`. It is fixed `(num_steps, num_envs)`; episodes here are ragged.
   GAE still goes through `ppo.buffer.compute_gae` UNCHANGED, one call per episode on
   `(T, 1)` arrays with `last_value = 0` and `last_done = 1` -- which is exactly the
   paper's "Bootstrap Value: No" -- and minibatching uses `np.array_split`, an exact
   partition whose chunks differ in size by at most one.
"""

from __future__ import annotations

import csv
import os
import time
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ppo.buffer import compute_gae
from ppo.config import save_config
from ppo.core import explained_variance
from ppo.utils import Logger, _normalize_obs_wrappers, obs_rms_state, setup_runtime
from ppo_sr.collect import PairedEpisodeCollector, make_sr_vector_env, relabel_and_select
from ppo_sr.config import SRArgs, parse_sr_args
from ppo_sr.core import SRActorCritic, normalize_anti_goal
from ppo_sr.rewards import GeodesicDistance, episode_reward, euclid

SIBLING_CSV_FIELDS = [
    "global_step", "iteration", "pair_index", "d_a", "d_b", "closer", "rho",
    "antigoal_c_x", "antigoal_c_y", "antigoal_f_x", "antigoal_f_y",
    "kept_closer", "kept_farther", "r_closer", "r_farther", "success_a", "success_b",
]

SR_CSV_FIELDS = [
    "global_step", "iteration", "n_pairs", "n_episodes", "n_retained", "accept_rate_c",
    "discarded_step_frac", "rho_p25", "rho_p50", "rho_p75", "terminal_reward_mean",
    "terminal_reward_std", "frac_reward_zero", "shaped_return_mean", "raw_return_mean",
    "d_to_goal_mean", "d_to_goal_p50", "success_rate", "collect_seconds",
    "reward_seconds", "update_seconds",
]


def _maze_of(envs) -> object:
    """The `MazeEnv.maze` of sub-env 0. One shared, read-only geometry for the whole
    vector env -- building one geodesic field set per sub-env would cost N times the
    Dijkstra and N times the memory for an identical answer.

    `.unwrapped` first: `make_sr_vector_env` wraps the `SyncVectorEnv` in
    `RecordEpisodeStatistics`, which has `.env`, not `.envs`."""
    return envs.unwrapped.envs[0].unwrapped.maze


def train(args: SRArgs) -> Path:
    device = setup_runtime(args)
    run_dir = Path("runs") / f"{args.run_name}__sr__{int(time.time())}"
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = Logger(args, run_dir)
    save_config(args, run_dir / "config.yaml")
    (run_dir / "seed.txt").write_text(f"{args.seed}\n")

    envs = make_sr_vector_env(args, run_dir.name)
    obs_dim = int(np.prod(envs.single_observation_space.shape))
    continuous = isinstance(envs.single_action_space, gym.spaces.Box)
    n_actions = envs.single_action_space.shape[0] if continuous else envs.single_action_space.n

    agent = SRActorCritic(
        obs_dim, n_actions, continuous=continuous, use_anti_goal=args.sr.use_anti_goal
    ).to(device)

    # ------------------------------------------------------------------ BC handoff
    # The ONLY addition Sibling Rivalry needs in order to start from a
    # demonstration-trained policy. It runs ONCE, before the optimizer exists and
    # before the first rollout, and touches nothing the update loop reads: no reward,
    # no sibling pairing, no anti-goal, no advantage, no schedule. PPO-SR after this
    # call is byte-identical to PPO-SR after an orthogonal init -- it merely starts
    # somewhere else. `init_from: ""` (the default, inherited from `ppo.config.Args`)
    # means this block does not execute at all, which is what keeps every existing
    # `sr_*` run reproducible.
    #
    # The obs_rms restore below is duplicated from `ppo_lag/train.py`, NOT factored
    # into a shared helper. `ppo.utils.load_init_checkpoint` does the same job, but it
    # calls `agent.load_state_dict` on the WHOLE agent, which cannot work here -- an
    # SRActorCritic's keys are `ac.*` plus `sr_critic.*`. Extracting the obs_rms half
    # into a common function would mean EDITING lines inside `ppo/utils.py`, and
    # `tests/test_ppo_sr.py::test_ppo_diff_under_ppo_is_still_purely_additive` pins
    # `git diff -U0 -- ppo/` to zero removed lines. Duplication is the cheaper price.
    if args.init_from:
        ckpt = agent.load_bc(args.init_from)
        # WHY THE STATISTICS MATTER AS MUCH AS THE WEIGHTS. On a `normalize_obs` env
        # the observation statistics ARE part of the policy: weights fitted against one
        # normalisation and then fed another compute a different function, with no error
        # raised. BC's statistics come from its demonstration set; a fresh PPO-SR env
        # starts at zero-mean/unit-variance and would hand the pretrained network inputs
        # on a completely different scale for the first several thousand steps -- exactly
        # while the policy is deciding what to do. Same class of bug as evaluating the
        # SB3 oracle without `vecnormalize.pkl` (-160 -> -1300).
        rms = ckpt.get("obs_rms")
        if isinstance(rms, list):  # pre-share_obs_rms checkpoints stored one per env
            rms = rms[0] if rms else None
        wrappers = _normalize_obs_wrappers(envs)
        if rms is not None and wrappers:
            shared = wrappers[0].obs_rms
            assert all(w.obs_rms is shared for w in wrappers), "call share_obs_rms first"
            shared.mean = np.asarray(rms["mean"], dtype=np.float64).copy()
            shared.var = np.asarray(rms["var"], dtype=np.float64).copy()
            shared.count = float(rms["count"])
        elif rms is None and wrappers:
            raise ValueError(
                f"{args.init_from} carries no obs_rms but this run normalises "
                f"observations; the pretrained weights would be fed a different "
                f"input distribution"
            )
        print(f"[ppo_sr] initialised actor from {args.init_from} "
              f"(sr_critic fresh: the anti-goal critic has no BC counterpart)")

    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    rng = np.random.default_rng(args.seed)
    collector = PairedEpisodeCollector(envs, args, device)

    geodesic = None
    geo_build_s = 0.0
    if args.sr.reward_mode == "geodesic_progress":
        t0 = time.time()
        geodesic = GeodesicDistance(
            _maze_of(envs),
            delta=args.sr.delta,
            resolution=args.sr.geodesic.resolution,
            ball_radius=args.sr.geodesic.ball_radius,
            precompute=args.sr.geodesic.precompute,
            quantise=args.sr.geodesic.quantise,
            max_fields=args.sr.geodesic.max_fields,
        )
        geo_build_s = time.time() - t0
        print(
            f"[ppo_sr] geodesic fields: {geodesic.n_fields} built in {geo_build_s:.2f}s "
            f"at resolution {args.sr.geodesic.resolution}"
        )

    sr_f = open(run_dir / "sr.csv", "w", newline="")
    sr_w = csv.writer(sr_f)
    sr_w.writerow(SR_CSV_FIELDS)
    sib_f = sib_w = None
    if args.sr.log_pairs:
        sib_f = open(run_dir / "sibling.csv", "w", newline="")
        sib_w = csv.writer(sib_f)
        sib_w.writerow(SIBLING_CSV_FIELDS)

    debug_ratio = os.environ.get("PPO_SR_DEBUG_RATIO") == "1"
    global_step = 0
    iteration = 0
    start = time.time()

    while global_step < args.total_timesteps:
        iteration += 1

        # ---- LR anneal on the STEP fraction, not the iteration index (see docstring).
        if args.anneal_lr:
            frac = max(0.0, 1.0 - global_step / max(1, args.total_timesteps))
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate

        # ==================================================================
        # BLOCK 1 -- paired episodic collection
        # ==================================================================
        t0 = time.time()
        episodes, cstats = collector.collect(agent)
        collect_s = time.time() - t0
        global_step += cstats.env_steps

        # ==================================================================
        # BLOCK 2 -- relabel, select, reward, value, GAE
        # ==================================================================
        t0 = time.time()
        is_sr = args.sr.reward_mode == "sr"
        if is_sr:
            retained, pair_stats = relabel_and_select(
                episodes, epsilon=args.sr.epsilon, delta=args.sr.delta
            )
        else:
            # The acceptance rule is part of Sibling Rivalry, not part of PPO. The
            # baselines keep every episode; all arms consume the same env steps.
            retained, pair_stats = list(episodes), []

        obs_rms = obs_rms_state(envs) if args.normalize_obs else None
        b_obs, b_gbar, b_act, b_logp, b_adv, b_ret, b_val = [], [], [], [], [], [], []
        terminal_rewards, shaped_returns = [], []

        for ep in retained:
            r = episode_reward(
                args.sr.reward_mode,
                ep.pos,
                ep.goal,
                anti_goal=ep.anti_goal if is_sr else None,
                geodesic=geodesic,
                delta=args.sr.delta,
            )
            terminal_rewards.append(float(r[-1]))
            shaped_returns.append(float(r.sum()))

            T = ep.length
            if args.sr.use_anti_goal:
                gbar = torch.as_tensor(
                    np.repeat(normalize_anti_goal(ep.anti_goal, obs_rms), T, axis=0),
                    device=device,
                )
            else:
                gbar = None

            with torch.no_grad():
                values = agent.get_value(ep.obs, gbar).reshape(-1)

            rew_t = torch.as_tensor(r, dtype=torch.float32, device=device).view(T, 1)
            dones = torch.zeros(T, 1, device=device)
            dones[0] = 1.0          # documentary: s_0 begins an episode. Never read by
                                    # compute_gae, which only touches dones[1..T-1].
            adv, ret = compute_gae(
                rew_t,
                values.view(T, 1),
                dones,
                # (1,)-shaped TENSORS, not floats: compute_gae does
                # `torch.zeros_like(last_value)`. last_done = 1 means "no bootstrap",
                # which is the paper's "Bootstrap Value: No".
                torch.zeros(1, device=device),
                torch.ones(1, device=device),
                args.gamma,
                args.gae_lambda,
            )

            b_obs.append(ep.obs)
            b_act.append(ep.actions)
            b_logp.append(ep.logprobs)
            b_adv.append(adv.view(-1))
            b_ret.append(ret.view(-1))
            b_val.append(values)
            if gbar is not None:
                b_gbar.append(gbar)

        b_obs = torch.cat(b_obs)
        b_act = torch.cat(b_act)
        b_logp = torch.cat(b_logp)
        b_adv = torch.cat(b_adv)
        b_ret = torch.cat(b_ret)
        b_val = torch.cat(b_val)
        b_gbar = torch.cat(b_gbar) if b_gbar else None
        B = b_obs.shape[0]
        reward_s = time.time() - t0

        # ==================================================================
        # BLOCK 3 -- the PPO update. VERBATIM from ppo/train.py; do not edit.
        # ==================================================================
        t0 = time.time()
        clipfracs: list[float] = []
        approx_kl = torch.zeros(())
        for epoch in range(args.update_epochs):
            for mb in np.array_split(rng.permutation(B), args.num_minibatches):
                if mb.size == 0:
                    continue
                idx = torch.as_tensor(mb, dtype=torch.long, device=device)
                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_obs[idx],
                    b_act[idx] if continuous else b_act[idx].long(),
                    gbar=None if b_gbar is None else b_gbar[idx],
                )

                logratio = newlogprob - b_logp[idx]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs.append(
                        ((ratio - 1.0).abs() > args.clip_coef).float().mean().item()
                    )
                    if debug_ratio and iteration == 1 and epoch == 0 and not clipfracs[:-1]:
                        # The continuous-action gate CLAUDE.md demands. Before ANY
                        # gradient step the policy is unchanged, so re-evaluating the
                        # stored actions must give exp(new - old) == 1 exactly. An
                        # action-dtype or shape bug shows up here as ratio ~2.6 and
                        # approx_kl ~5 while the loss stays finite.
                        print(
                            f"ratio mean={ratio.mean().item():.8f} "
                            f"min={ratio.min().item():.8f} max={ratio.max().item():.8f}",
                            flush=True,
                        )

                mb_advantages = b_adv[idx]

                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                        mb_advantages.std() + 1e-8
                    )

                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(
                    ratio, 1 - args.clip_coef, 1 + args.clip_coef
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                newvalue = newvalue.view(-1)

                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_ret[idx]) ** 2
                    v_clipped = b_val[idx] + torch.clamp(
                        newvalue - b_val[idx], -args.clip_coef, args.clip_coef
                    )
                    v_loss_clipped = (v_clipped - b_ret[idx]) ** 2
                    v_loss_max = torch.max(v_loss_clipped, v_loss_unclipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_ret[idx]) ** 2).mean()

                entropy_loss = entropy.mean()

                loss = pg_loss - args.ent_coef * entropy_loss + args.vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break
        update_s = time.time() - t0

        # ==================================================================
        # BLOCK 4 -- logging
        # ==================================================================
        ev = explained_variance(b_val.detach().cpu().numpy(), b_ret.detach().cpu().numpy())
        logger.log_update(
            global_step,
            iteration,
            lr=optimizer.param_groups[0]["lr"],
            policy_loss=pg_loss.item(),
            value_loss=v_loss.item(),
            entropy=entropy.mean().item(),
            approx_kl=approx_kl.item(),
            clipfrac=float(np.mean(clipfracs)) if clipfracs else 0.0,
            explained_variance=ev,
        )
        _log_episodes(logger, episodes, args.num_envs, global_step)
        _write_sr_row(
            sr_w, sib_w, global_step, iteration, args, episodes, retained, pair_stats,
            cstats, terminal_rewards, shaped_returns, collect_s, reward_s, update_s,
        )

    if args.save_model:
        torch.save(
            {
                # ActorCritic-shaped, so scripts/eval.py loads it unchanged.
                "state_dict": agent.eval_compatible_state_dict(),
                "sr_critic": agent.sr_critic.state_dict() if agent.use_anti_goal else None,
                "args": asdict(args),
                "global_step": global_step,
                "obs_rms": obs_rms_state(envs),
                # HONESTY MARKER. Under use_anti_goal the ActorCritic half's CRITIC is
                # never trained -- its output is discarded, so it carries no gradient and
                # sits at its orthogonal init. eval.py only calls act(), which is
                # actor-only, so this is harmless there. Do not read a value out of it.
                "critic_is_stale": agent.critic_is_stale(),
                # Where this run started, so a run dir is self-describing.
                "init_from": args.init_from,
            },
            run_dir / "model.pt",
        )

    sr_f.close()
    if sib_f is not None:
        sib_f.close()
    envs.close()
    logger.close()
    print(
        f"[ppo_sr] {args.sr.reward_mode} seed {args.seed}: {global_step} steps in "
        f"{time.time() - start:.1f}s -> {run_dir}"
    )
    return run_dir


def _log_episodes(logger: Logger, episodes, num_envs: int, global_step: int) -> None:
    """Feed our own episode records into the shared `Logger`.

    `RecordEpisodeStatistics` cannot be used here (see `ppo_sr/collect.py`), so we build
    the payload `Logger.log_step_infos` expects by hand. The return recorded is the ENV's
    OWN sparse return on every arm -- never the shaped one -- so `episodes.csv` means the
    same thing across the four arms and their curves can be overlaid. Shaped returns go
    to `sr.csv`.
    """
    r = np.zeros(num_envs, dtype=np.float64)
    length = np.zeros(num_envs, dtype=np.int64)
    succ = np.zeros(num_envs, dtype=bool)
    mask = np.zeros(num_envs, dtype=bool)
    for ep in episodes:
        i = ep.env_index
        r[i], length[i], succ[i], mask[i] = ep.raw_return, ep.length, ep.success, True
    logger.log_step_infos(
        {"episode": {"r": r, "l": length}, "_episode": mask, "final_info": {"success": succ}},
        global_step,
    )


def _write_sr_row(
    sr_w, sib_w, global_step, iteration, args, episodes, retained, pair_stats,
    cstats, terminal_rewards, shaped_returns, collect_s, reward_s, update_s,
) -> None:
    rho = np.array([p.rho for p in pair_stats], dtype=np.float64)
    tr = np.asarray(terminal_rewards, dtype=np.float64)
    d_goal = np.array([euclid(e.terminal(), e.goal) for e in episodes], dtype=np.float64)
    accept = (
        float(np.mean([p.kept_closer for p in pair_stats])) if pair_stats else float("nan")
    )
    sr_w.writerow([
        global_step, iteration, cstats.pairs, cstats.episodes, len(retained), accept,
        cstats.discarded_step_frac,
        *(np.percentile(rho, [25, 50, 75]).tolist() if rho.size else [float("nan")] * 3),
        float(tr.mean()) if tr.size else float("nan"),
        float(tr.std()) if tr.size else float("nan"),
        float((tr == 0.0).mean()) if tr.size else float("nan"),
        float(np.mean(shaped_returns)) if shaped_returns else float("nan"),
        float(np.mean([e.raw_return for e in episodes])),
        float(d_goal.mean()), float(np.median(d_goal)),
        float(np.mean([e.success for e in episodes])),
        collect_s, reward_s, update_s,
    ])
    if sib_w is not None:
        for p in pair_stats:
            sib_w.writerow([
                global_step, iteration, p.pair_index, p.d_a, p.d_b, p.closer, p.rho,
                p.anti_goal_c[0], p.anti_goal_c[1], p.anti_goal_f[0], p.anti_goal_f[1],
                int(p.kept_closer), int(p.kept_farther), p.r_closer, p.r_farther,
                int(p.success_a), int(p.success_b),
            ])


if __name__ == "__main__":
    train(parse_sr_args())
