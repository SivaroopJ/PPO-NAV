"""Paired, episode-level rollout collection -- the one thing Sibling Rivalry needs that
`ppo/train.py`'s fixed-length segment collection cannot provide.

WHY EPISODES AND NOT SEGMENTS
-----------------------------
`ppo/train.py` collects `num_steps` transitions per sub-env and cuts wherever that lands,
which is exactly right for a per-step reward. SR needs three things it cannot give:

  1. COMPLETE episodes -- the reward is a function of the TERMINAL state.
  2. PAIRS of episodes sharing the same (s0, g), from the same policy.
  3. A relabeling step that happens after both members of a pair have finished.

Trott et al. say so explicitly: "our method does require that full-episode rollouts are
sampled in between parameter updates ... and that experimental control over episode
conditions (s0 and g) is available."

HOW THE PAIRING IS DONE: ONE SEED, TWO SUB-ENVS
-----------------------------------------------
`SyncVectorEnv.reset` accepts a per-sub-env seed list. Handing sub-envs 2i and 2i+1 the
SAME seed makes their `(s0, g)` byte-identical, because every source of episode variation
in PointMaze goes through `self.np_random`: the goal cell, the goal jitter, the reset cell,
the reset jitter -- and the initial velocity is not random at all (`point.py::reset_model`
is `set_state(init_qpos, init_qvel)`). Verified: identical actions from a paired reset
produce identical trajectories, so the ONLY source of sibling divergence is the policy's
own action sampling. That is precisely the paper's definition of sibling rollouts, and it
needs no new environment code.

THREE TRAPS, ALL OF WHICH ARE PINNED BY TESTS
---------------------------------------------
* THE PAIR ASSERTION MUST READ RAW STATE, NEVER OBSERVATIONS.
  `NormalizeObservation.observation` UPDATES the running statistics before normalising,
  and `share_obs_rms` gives every sub-env one shared estimator which `SyncVectorEnv`
  updates sequentially by index. So sibling 2i+1 normalises against a statistic that
  sibling 2i just moved: identical raw states produce numerically DIFFERENT observations.
  The drift is O((x-mean)/count) and utterly irrelevant to the algorithm -- SR requires
  the same (s0, g), which is a property of raw state -- but an assertion written against
  observations would fire on every reset under `normalize_obs: true`, which is mandatory
  on PointMaze. Hence `RawState`.

* `RecordEpisodeStatistics` CANNOT BE USED FOR EPISODE ACCOUNTING HERE.
  It is also why this file does its own. `SyncVectorEnv.reset` POPS "reset_mask" out of
  `options` before the statistics wrapper checks for it, so a partial reset zeroes every
  env's counters. We sidestep that by resetting the whole batch at once (for which the
  full zeroing is correct) -- but we still cannot use its records, because they would
  include the junk post-autoreset episodes that this collector discards. Doing our own
  accounting has a second payoff: `episodes.csv::episodic_return` records the RAW
  SPARSE env return on every arm, so the four arms' learning curves are directly
  comparable even though their training rewards are not.

* POST-AUTORESET TRANSITIONS ARE JUNK AND MUST BE DROPPED.
  Under `AutoresetMode.SAME_STEP` a sub-env that finishes is reset inside the same
  `step()` call and immediately starts a new episode. We keep STEPPING it -- feeding it
  zeros instead would push the shared `obs_rms` toward a "stationary ball" distribution
  the training data never contains -- but we stop RECORDING it. `discarded_step_frac` is
  logged every iteration: it is the honest measure of the compute tax that paired,
  synchronised collection imposes, and it belongs in any SR-versus-baseline cost claim.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
import torch
from gymnasium.vector import AutoresetMode

from ppo.utils import make_env, share_count_table, share_curriculum, share_obs_rms
from ppo_sr.rewards import euclid


class RawState(gym.Wrapper):
    """Publish the raw world-frame ball position and goal into `info`.

    Placed OUTERMOST inside each sub-env but INSIDE `SyncVectorEnv`. That position
    matters: autoreset happens at the vector level, so at the moment `self.env.step()`
    returns, the underlying `PointMazeEnv` still holds the TERMINAL state. Under
    `AutoresetMode.SAME_STEP` the vector env then files this info dict under
    `infos["final_info"]`, which is how the collector obtains `m(s_T)` exactly, rather
    than by trying to invert observation normalisation.

    Both values are always float arrays, never `None`: gymnasium's vector info
    aggregation promotes a `None` into a `dtype=object` array (CLAUDE.md records this
    costing a day on `info["shortest_path"]`).
    """

    RAW_XY = "raw_xy"
    RAW_GOAL = "raw_goal"

    def _raw(self) -> tuple[np.ndarray, np.ndarray]:
        u = self.env.unwrapped
        return (
            np.asarray(u.data.qpos[:2], dtype=np.float64).copy(),
            np.asarray(u.goal, dtype=np.float64).copy(),
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        xy, goal = self._raw()          # `u.goal` is created in reset(); safe from here on
        info[self.RAW_XY], info[self.RAW_GOAL] = xy, goal
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        xy, goal = self._raw()
        info[self.RAW_XY], info[self.RAW_GOAL] = xy, goal
        return obs, reward, terminated, truncated, info


def make_sr_vector_env(args, run_name: str) -> gym.vector.VectorEnv:
    """`ppo.utils.make_vector_env` with `RawState` added, and nothing else changed.

    Only the ~20-line VECTOR-level assembly is duplicated; the per-env wrapper stack
    comes from `ppo.utils.make_env` verbatim, so the SR arms and a vanilla PPO run see
    byte-identical environments.
    """
    # MAZE BANK (Track B). When `args.maze_bank` is non-empty, sub-envs are handed
    # DIFFERENT layouts so one policy trains across many geometries at once.
    #
    # The assignment is by PAIR, not by sub-env: Sibling Rivalry pairs sub-envs 2i and
    # 2i+1 and requires them to be the same task -- `_assert_pairs_match` checks the raw
    # start and goal agree on every reset. Giving pair p the maze `bank[p % len(bank)]`
    # keeps both members on the same map with the same seed, so the pairing invariant is
    # untouched and the ONLY thing that changed is the environment distribution. That is
    # the same category of change the week-3 audit classes as PPO-preserving (a reset
    # distribution, not a learning rule).
    #
    # Empty bank => this block does nothing and the vector env is byte-identical.
    bank = list(getattr(args, "maze_bank", []) or [])
    if bank:
        from copy import deepcopy

        from ppo_sr.test_mazes import maze_map as bank_map

        def _make(i):
            a = deepcopy(args)
            a.env_kwargs = {**dict(args.env_kwargs), "maze_map": bank_map(bank[(i // 2) % len(bank)])}
            return RawState(make_env(a, i, run_name)())
    else:
        def _make(i):
            return RawState(make_env(args, i, run_name)())

    envs = gym.vector.SyncVectorEnv(
        [(lambda i=i: _make(i)) for i in range(args.num_envs)],
        autoreset_mode=AutoresetMode.SAME_STEP,
    )
    envs = gym.wrappers.vector.RecordEpisodeStatistics(envs)
    space = envs.single_action_space
    assert isinstance(space, gym.spaces.Discrete) or (
        isinstance(space, gym.spaces.Box) and len(space.shape) == 1
    ), f"unsupported action space {space}; ppo/core.py implements Discrete and 1-D Box only"
    if args.normalize_obs:
        share_obs_rms(envs)
    if args.count_bonus > 0.0:
        share_count_table(envs)
    if args.curriculum.enabled:
        share_curriculum(envs)
    return envs


@dataclass
class Episode:
    """One complete, recorded episode. `pos` holds T+1 raw states s_0 .. s_T."""

    obs: torch.Tensor          # (T, obs_dim)   normalised, exactly as fed to the policy
    actions: torch.Tensor      # (T, act_dim)   float32, UNCLIPPED (CLAUDE.md invariant)
    logprobs: torch.Tensor     # (T,)           log pi_old(a|s,g); independent of the anti-goal
    pos: np.ndarray            # (T+1, 2)       raw world frame
    goal: np.ndarray           # (2,)           raw world frame
    raw_return: float          # the ENV's own sparse return -- the comparable metric
    success: bool
    env_index: int
    pair_index: int
    anti_goal: np.ndarray | None = None   # filled in by relabel(), SR only
    role: str = ""                        # "closer" / "farther" / "" for non-SR arms

    @property
    def length(self) -> int:
        return int(self.actions.shape[0])

    def terminal(self) -> np.ndarray:
        return self.pos[-1]


@dataclass
class PairStats:
    """One row of `sibling.csv` -- per PAIR, never per timestep."""

    pair_index: int
    d_a: float
    d_b: float
    closer: str            # "a" or "b"
    rho: float             # d(s_T^c, s_T^f), the quantity epsilon is compared against
    anti_goal_c: tuple[float, float]
    anti_goal_f: tuple[float, float]
    kept_closer: bool
    kept_farther: bool
    r_closer: float = float("nan")
    r_farther: float = float("nan")
    success_a: bool = False
    success_b: bool = False


@dataclass
class CollectStats:
    env_steps: int = 0
    recorded_steps: int = 0
    episodes: int = 0
    pairs: int = 0
    successes: int = 0

    @property
    def discarded_step_frac(self) -> float:
        if self.env_steps == 0:
            return 0.0
        return 1.0 - self.recorded_steps / self.env_steps


class PairedEpisodeCollector:
    """Collects `num_envs // 2` sibling pairs of complete episodes per call."""

    def __init__(self, envs, args, device: torch.device) -> None:
        if args.num_envs % 2 != 0:
            raise ValueError(f"num_envs must be even for sibling pairing, got {args.num_envs}")
        self.envs = envs
        self.args = args
        self.device = device
        self.n_pairs = args.num_envs // 2
        # A SEPARATE stream from the minibatch rng, so that changing the batch schedule
        # does not change which episodes are sampled.
        self.seed_rng = np.random.default_rng(args.seed + 1)
        self.horizon = int(args.env_kwargs.get("max_episode_steps", 0)) or None
        self.delta = float(args.sr.delta)

    # ------------------------------------------------------------------ collection
    def collect(self, agent) -> tuple[list[Episode], CollectStats]:
        args, envs, device = self.args, self.envs, self.device
        n = args.num_envs

        seeds: list[int] = []
        for _ in range(self.n_pairs):
            s = int(self.seed_rng.integers(0, 2**31 - 1))
            seeds.extend([s, s])
        obs_np, infos = envs.reset(seed=seeds)

        raw_xy = np.asarray(infos[RawState.RAW_XY], dtype=np.float64).reshape(n, 2)
        raw_goal = np.asarray(infos[RawState.RAW_GOAL], dtype=np.float64).reshape(n, 2)
        self._assert_pairs_match(raw_xy, raw_goal)

        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
        collecting = np.ones(n, dtype=bool)
        buf_obs: list[list[torch.Tensor]] = [[] for _ in range(n)]
        buf_act: list[list[torch.Tensor]] = [[] for _ in range(n)]
        buf_lgp: list[list[torch.Tensor]] = [[] for _ in range(n)]
        buf_pos: list[list[np.ndarray]] = [[raw_xy[i].copy()] for i in range(n)]
        goals = raw_goal.copy()
        raw_return = np.zeros(n, dtype=np.float64)
        success = np.zeros(n, dtype=bool)

        stats = CollectStats(pairs=self.n_pairs)
        # +2 is slack: the env's own TimeLimit must fire first, and if it does not we
        # want a loud failure rather than an infinite loop.
        cap = (self.horizon or 10_000) + 2
        step = 0
        while collecting.any() and step < cap:
            with torch.no_grad():
                action, logprob = agent.rollout_action(obs_t)
            next_obs_np, reward, terminations, truncations, infos = envs.step(
                action.cpu().numpy()
            )
            done = np.asarray(terminations, bool) | np.asarray(truncations, bool)
            stats.env_steps += int(n)

            step_xy = np.asarray(infos[RawState.RAW_XY], dtype=np.float64).reshape(n, 2)
            final = infos.get("final_info") or {}
            final_xy = final.get(RawState.RAW_XY)
            if final_xy is not None:
                final_xy = np.asarray(final_xy, dtype=np.float64).reshape(n, 2)

            live = np.flatnonzero(collecting)
            for i in live:
                buf_obs[i].append(obs_t[i])
                buf_act[i].append(action[i])
                buf_lgp[i].append(logprob[i])
                raw_return[i] += float(reward[i])
                stats.recorded_steps += 1
                if done[i]:
                    # THE TERMINAL STATE, taken from final_info: `infos[RAW_XY][i]` has
                    # already been overwritten by the autoreset's fresh start state.
                    if final_xy is None:
                        raise RuntimeError(
                            "episode ended but infos['final_info']['raw_xy'] is missing; "
                            "AutoresetMode.SAME_STEP is required (see ppo/utils.py)"
                        )
                    buf_pos[i].append(final_xy[i].copy())
                    # Success from the raw geometry, which IS the env's own test
                    # (maze_v4.py: norm <= 0.45). Deriving it here rather than reading
                    # info["success"] keeps the reward's success set and the logged
                    # success rate the same quantity by construction.
                    success[i] = euclid(final_xy[i], goals[i]) <= self.delta
                    collecting[i] = False
                else:
                    buf_pos[i].append(step_xy[i].copy())

            obs_t = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
            step += 1

        if collecting.any():
            raise RuntimeError(
                f"{int(collecting.sum())} episode(s) did not finish within {cap} steps. "
                "Set env_kwargs.max_episode_steps so the env truncates."
            )

        episodes: list[Episode] = []
        for i in range(n):
            episodes.append(
                Episode(
                    obs=torch.stack(buf_obs[i]),
                    actions=torch.stack(buf_act[i]),
                    logprobs=torch.stack(buf_lgp[i]),
                    pos=np.asarray(buf_pos[i], dtype=np.float64),
                    goal=goals[i].copy(),
                    raw_return=float(raw_return[i]),
                    success=bool(success[i]),
                    env_index=i,
                    pair_index=i // 2,
                )
            )
        stats.episodes = len(episodes)
        stats.successes = int(success.sum())
        return episodes, stats

    def _assert_pairs_match(self, raw_xy: np.ndarray, raw_goal: np.ndarray) -> None:
        """Sibling pairs must start from the same raw state and share the same goal.

        Checked on every reset, not once: if `RawState` were ever moved, the vector env
        switched to `AsyncVectorEnv`, or the env's reset stopped being a pure function of
        the seed, SR would quietly degrade into 'shaping against an unrelated state' --
        a failure with no visible symptom other than a mediocre learning curve.
        """
        for p in range(self.n_pairs):
            a, b = 2 * p, 2 * p + 1
            if not (np.allclose(raw_xy[a], raw_xy[b]) and np.allclose(raw_goal[a], raw_goal[b])):
                raise AssertionError(
                    f"sibling pair {p} did not start from the same (s0, g): "
                    f"s0 {raw_xy[a]} vs {raw_xy[b]}, g {raw_goal[a]} vs {raw_goal[b]}. "
                    "SR requires it (Trott et al. Algorithm 1, line 2)."
                )


# ------------------------------------------------------------------- relabel + select
def relabel_and_select(
    episodes: list[Episode],
    *,
    epsilon: float,
    delta: float,
) -> tuple[list[Episode], list[PairStats]]:
    """Trott et al. Algorithm 1, lines 5-13, transcribed.

        Relabel tau_a with gbar <- m(s_T^b);  relabel tau_b with gbar <- m(s_T^a)
        tau_c is whichever ended CLOSER to g; tau_f is the other
        ALWAYS add tau_f
        add tau_c only if  d(s_T^c, s_T^f) < epsilon  OR  d(s_T^c, g) < delta

    Returns the retained episodes (each carrying its `anti_goal`) and one `PairStats`
    per pair. Applied ONLY on the SR arm -- the baselines keep every episode, because
    the selection rule is part of Sibling Rivalry, not part of PPO. Both arms therefore
    consume the same number of ENVIRONMENT STEPS, which is the x-axis of every curve;
    SR simply trains on fewer of them, and that is the algorithm, not a handicap.
    """
    kept: list[Episode] = []
    stats: list[PairStats] = []
    by_pair: dict[int, list[Episode]] = {}
    for ep in episodes:
        by_pair.setdefault(ep.pair_index, []).append(ep)

    for pair_index in sorted(by_pair):
        members = by_pair[pair_index]
        if len(members) != 2:
            raise ValueError(f"pair {pair_index} has {len(members)} members, expected 2")
        a, b = sorted(members, key=lambda e: e.env_index)
        goal = a.goal
        d_a, d_b = euclid(a.terminal(), goal), euclid(b.terminal(), goal)
        if d_a <= d_b:
            closer, farther, d_c, tag = a, b, d_a, "a"
        else:
            closer, farther, d_c, tag = b, a, d_b, "b"

        # MUTUAL relabeling: each sibling's anti-goal is the OTHER's terminal state.
        closer.anti_goal = farther.terminal().copy()
        farther.anti_goal = closer.terminal().copy()
        closer.role, farther.role = "closer", "farther"

        rho = euclid(closer.terminal(), farther.terminal())
        keep_closer = bool(rho < epsilon or d_c < delta)

        kept.append(farther)                 # tau_f is ALWAYS retained
        if keep_closer:
            kept.append(closer)

        stats.append(
            PairStats(
                pair_index=pair_index,
                d_a=d_a,
                d_b=d_b,
                closer=tag,
                rho=rho,
                anti_goal_c=(float(closer.anti_goal[0]), float(closer.anti_goal[1])),
                anti_goal_f=(float(farther.anti_goal[0]), float(farther.anti_goal[1])),
                kept_closer=keep_closer,
                kept_farther=True,
                success_a=a.success,
                success_b=b.success,
            )
        )
    return kept, stats
