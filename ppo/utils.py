"""Runtime setup, env construction and logging. GIVEN — you do not need to edit this.

Everything here is infrastructure rather than algorithm. Two functions deserve
your attention anyway, because they are where gymnasium 1.3 differs from the
cleanrl reference and you cannot derive them from it:

  * `make_vector_env`  -- passes AutoresetMode.SAME_STEP
  * `Logger.log_step_infos` -- reads the 1.3 dict-of-arrays episode stats

See reference/README.md for why both are necessary.
"""

from __future__ import annotations

import csv
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium.vector import AutoresetMode
from torch.utils.tensorboard import SummaryWriter

from ppo.config import Args, save_config


def setup_runtime(args: Args) -> torch.device:
    """Seeding (cleanrl ppo.py:153-157) plus shared-server thread etiquette."""
    torch.set_num_threads(args.torch_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # already set by an earlier call in this process; harmless

    want = str(args.torch_threads)
    if os.environ.get("OMP_NUM_THREADS") not in (want, None):
        print(
            f"WARNING: OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')} but "
            f"torch_threads={want}. OpenMP reads that variable at import time, so "
            f"the pool is already sized. Prefer `make`, or `source scripts/env.sh`."
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    return device


def register_optional_envs(env_id: str) -> None:
    """Register env families that live in optional dependencies.

    `import envs` registers GridNav as an import side effect, but ppo/train.py
    deliberately never imports `envs` (see envs/adapters.py) -- so a PointMaze id
    reaches gym.make with nothing registered and dies with a bare
    "Environment `PointMaze_UMazeDense` doesn't exist", which reads like a typo
    rather than a missing import.
    """
    if env_id.startswith(("PointMaze", "AntMaze", "Fetch", "AdroitHand")):
        try:
            import gymnasium_robotics
        except ImportError as exc:  # pragma: no cover - depends on the extra
            raise SystemExit(
                f"{env_id} needs gymnasium-robotics: "
                'uv pip install --python .venv/bin/python -e ".[robotics]"'
            ) from exc
        gym.register_envs(gymnasium_robotics)


def make_env(args: Args, idx: int, run_name: str, render_mode: str | None = None):
    """Thunk factory. cleanrl ppo.py:81-91, plus the observation adapter.

    The adapter is what keeps ppo/ usable on envs other than GridNav: it is a
    no-op for a flat float32 Box, and one-hots / flattens anything else.
    """

    def thunk():
        from envs.adapters import adapt_observations
        from envs.wrappers import (
            CountBonusWrapper,
            CountTable,
            CurriculumState,
            CurriculumWrapper,
            EpisodeCostWrapper,
            build_ladder,
        )

        register_optional_envs(args.env_id)

        kwargs = dict(args.env_kwargs)
        if args.env_id.startswith("GridNav"):
            kwargs = asdict(args.env)
        if args.capture_video and idx == 0:
            env = gym.make(args.env_id, render_mode="rgb_array", **kwargs)
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(args.env_id, render_mode=render_mode, **kwargs)
        # The curriculum goes on innermost, so it mutates the GridNav config
        # before any other wrapper reads a reward derived from it, and so its
        # reset() runs before EpisodeCostWrapper zeroes the accumulator.
        #
        # The ladder is built from the config's OWN value as the target: the
        # `env:` block declares the hard task, `curriculum.start` the easy one.
        # Building the GridNavConfig for every rung here is not decoration --
        # mutating cfg.constraint later bypasses GridNavConfig.__post_init__, so
        # a rung that does not fit in the grid would otherwise surface as a
        # RuntimeError from the region sampler thousands of episodes in.
        # Continuous soft constraints go on INNERMOST of all, before the cost
        # accumulator and before adapt_observations, so obs["achieved_goal"] is
        # still the Dict entry it reads the agent's xy from. Constructed ONLY
        # when enabled -- "off" must mean the wrapper does not exist, not that it
        # adds zero, or the golden transition-stream hash moves.
        if args.cconstraint.enabled:
            from envs.continuous_constraints import ContinuousConstraintWrapper

            env = ContinuousConstraintWrapper(env, args.cconstraint)

        # Wall ranging goes OUTSIDE the constraint wrapper and still inside
        # adapt_observations, so the flattened layout is
        #     obs[0:8] pos|goal|pos|vel | obs[8:8+n_rays] rays | constraint features
        # and the 8-float prefix every checkpoint and every planner slice depends on is
        # untouched. Constructed ONLY when enabled -- see envs/lidar.py.
        if getattr(args, "lidar", None) is not None and args.lidar.enabled:
            from envs.lidar import LidarObservationWrapper

            env = LidarObservationWrapper(env, args.lidar)

        if args.curriculum.enabled:
            knob = args.curriculum.knob
            target = getattr(args.env.constraint, knob)
            ladder = build_ladder(knob, args.curriculum.start, target, args.curriculum.rungs)
            for rung in ladder:
                probe = asdict(args.env)
                probe["constraint"] = {**probe["constraint"], knob: rung}
                type(args.env)(**probe)  # raises if this rung cannot be placed
            env = CurriculumWrapper(
                env,
                CurriculumState(
                    ladder,
                    window=args.curriculum.window,
                    up=args.curriculum.up,
                    down=args.curriculum.down,
                    total_steps=args.total_timesteps,
                    patience_frac=args.curriculum.patience_frac,
                ),
                knob,
            )

        # Intrinsic reward goes on FIRST, so everything downstream -- the cost
        # accumulator, the observation adapter, the episode statistics -- sees
        # one env with one reward. Each sub-env starts with its own table; the
        # tables are collapsed into one by share_count_table() once the vector
        # env exists, for the same reason share_obs_rms() exists.
        if args.count_bonus > 0.0:
            env = CountBonusWrapper(
                env,
                CountTable(
                    beta=args.count_bonus,
                    total_steps=args.total_timesteps,
                    anneal_frac=args.count_bonus_anneal_frac,
                ),
            )
        # Accumulate info["cost"] into info["episode_cost"] at episode end.
        # Without this, Logger falls back to the FINAL STEP's cost, which equals
        # the episode total only while hazard_terminates=True (lava can then be
        # touched at most once) and silently under-counts otherwise.
        # Free on envs that emit no cost -- episode_cost is simply 0.0.
        env = EpisodeCostWrapper(env)
        env = adapt_observations(env)

        # Detail #14/#15 of the 37. Order matters: normalise AFTER flattening,
        # and clip after normalising. Off by default -- see Args.normalize_obs
        # for why GridNav must never turn this on.
        if args.normalize_obs:
            env = gym.wrappers.NormalizeObservation(env)
            env = gym.wrappers.TransformObservation(
                env,
                lambda o: np.clip(o, -10.0, 10.0).astype(np.float32),
                env.observation_space,
            )
        if args.normalize_reward:
            env = gym.wrappers.NormalizeReward(env, gamma=args.gamma)
            env = gym.wrappers.TransformReward(env, lambda r: float(np.clip(r, -10.0, 10.0)))
        return env

    return thunk


def _sub_env_wrappers(envs: gym.vector.VectorEnv, cls) -> list:
    """Every wrapper of type `cls` in the sub-env stacks, in env order.

    Shared by the three share_* helpers below, which all exist for the same
    reason: a running statistic living in a PER-ENV wrapper is silently wrong
    when there are N of them.
    """
    found = []
    for sub in envs.unwrapped.envs:
        env = sub
        while isinstance(env, gym.Wrapper):
            if isinstance(env, cls):
                found.append(env)
                break
            env = env.env
    return found


def _normalize_obs_wrappers(envs: gym.vector.VectorEnv) -> list:
    """Every NormalizeObservation wrapper in the sub-env stacks, in env order."""
    return _sub_env_wrappers(envs, gym.wrappers.NormalizeObservation)


def share_obs_rms(envs: gym.vector.VectorEnv) -> None:
    """Make all sub-envs share ONE set of observation statistics.

    gymnasium's NormalizeObservation is a per-ENV wrapper, so N parallel envs
    keep N independent running means and each normalises with statistics drawn
    from 1/N of the data. SB3's VecNormalize keeps a single shared estimate, and
    that difference is not academic: the reward-side version of it (per-sub-env
    NormalizeReward) cost Pendulum -920 against -213 with it off, because the
    envs disagreed about the scale most sharply early in training, exactly when
    the policy is deciding how much to explore. See RESULTS_POINTMAZE.md section 2.

    The vector-level gymnasium wrapper is NOT an option here: it asserts
    `autoreset_mode in {AutoresetMode.NEXT_STEP}`, and this project runs
    SAME_STEP (see make_vector_env). So instead every sub-env wrapper is handed
    the SAME RunningMeanStd instance. RunningMeanStd.update mutates in place, so
    the N updates per vector step all accumulate into one estimate -- the same
    quantity VecNormalize maintains, just updated N times per step with one
    sample each rather than once with N.

    All wrappers start from identical zero/one statistics, so nothing is
    discarded by overwriting them.

    Only valid for SyncVectorEnv: sub-envs step sequentially in this process, so
    the shared object needs no locking. AsyncVectorEnv runs sub-envs in separate
    processes and each would silently get its own copy.
    """
    assert isinstance(
        envs.unwrapped, gym.vector.SyncVectorEnv
    ), "shared obs statistics require SyncVectorEnv; see the docstring"
    wrappers = _normalize_obs_wrappers(envs)
    if not wrappers:
        return
    shared = wrappers[0].obs_rms
    for w in wrappers[1:]:
        w.obs_rms = shared


def _count_bonus_wrappers(envs: gym.vector.VectorEnv) -> list:
    """Every CountBonusWrapper in the sub-env stacks, in env order."""
    from envs.wrappers import CountBonusWrapper

    return _sub_env_wrappers(envs, CountBonusWrapper)


def share_count_table(envs: gym.vector.VectorEnv) -> None:
    """Make all sub-envs share ONE visit-count table.

    The exact shape of the trap share_obs_rms() documents, one wrapper along:
    a count table is a running statistic held by a PER-ENV wrapper, so N
    parallel envs would keep N independent tables, each seeing 1/N of the
    visits. Every state would look N times rarer than it is (a bonus ~sqrt(N)
    too large, 2.8x at num_envs=8) and the sub-envs would disagree about which
    states are novel -- the disagreement being the part that cost Pendulum -920
    against -213 on the reward-normalisation version of this bug.

    All tables are empty at construction, so nothing is discarded by
    overwriting them, and the step counter that drives the anneal is shared
    along with the counts -- which is what makes it count TOTAL env steps rather
    than per-sub-env steps, i.e. the same clock `total_timesteps` is measured on.

    SyncVectorEnv only, for share_obs_rms's reason: sub-envs step sequentially
    in this process, so the shared object needs no locking, while AsyncVectorEnv
    would hand each process its own copy and silently reintroduce the bug.
    """
    assert isinstance(
        envs.unwrapped, gym.vector.SyncVectorEnv
    ), "a shared count table requires SyncVectorEnv; see the docstring"
    wrappers = _count_bonus_wrappers(envs)
    if not wrappers:
        return
    shared = wrappers[0].table
    for w in wrappers[1:]:
        w.table = shared


def share_curriculum(envs: gym.vector.VectorEnv) -> None:
    """Make all sub-envs share ONE curriculum level and success window.

    The third instance of the trap `share_obs_rms` documents, and the one where
    the consequence is least obvious. Eight private curricula would each see an
    eighth of the episodes, so each would need eight times as long to fill its
    success window, and -- because the seeds diverge -- they would promote at
    different times and sit at DIFFERENT DIFFICULTIES simultaneously. The agent
    would then be training on a mixture of tasks that nobody chose and that no
    config records, which makes the run uninterpretable rather than merely slow.

    Sharing also makes `window` mean what it says: 200 episodes of experience,
    not 200 per sub-env.

    SyncVectorEnv only, for the reason share_obs_rms gives -- sub-envs step
    sequentially in this process, so the shared object needs no locking, while
    AsyncVectorEnv would hand each process its own copy.
    """
    from envs.wrappers import CurriculumWrapper

    assert isinstance(
        envs.unwrapped, gym.vector.SyncVectorEnv
    ), "a shared curriculum requires SyncVectorEnv; see the docstring"
    wrappers = _sub_env_wrappers(envs, CurriculumWrapper)
    if not wrappers:
        return
    shared = wrappers[0].state
    for w in wrappers[1:]:
        w.state = shared


def obs_rms_state(envs: gym.vector.VectorEnv) -> dict | None:
    """The shared running observation statistics, or None if not normalising.

    These are LEARNED STATE, not hyperparameters. A policy trained on normalised
    observations computes a different function if evaluated without the same
    mean/var, so a checkpoint that omits them scores worse than the training
    curve claims -- reproducibly, and with no error message. SB3 has the same
    trap: evaluating its PointMaze policy without vecnormalize.pkl moved
    Pendulum from -160 to -1300. Hence save_checkpoint stores them.
    """
    wrappers = _normalize_obs_wrappers(envs)
    if not wrappers:
        return None
    rms = wrappers[0].obs_rms
    assert all(
        w.obs_rms is rms for w in wrappers
    ), "sub-envs hold different statistics objects -- was share_obs_rms() called?"
    return {"mean": rms.mean.copy(), "var": rms.var.copy(), "count": float(rms.count)}


def make_vector_env(args: Args, run_name: str) -> gym.vector.VectorEnv:
    """cleanrl ppo.py:161-165, with the two gymnasium-1.3 fixes."""
    envs = gym.vector.SyncVectorEnv(
        [make_env(args, i, run_name) for i in range(args.num_envs)],
        # NON-NEGOTIABLE. gymnasium >=1.0 defaults to NEXT_STEP, which injects a
        # dummy transition (terminal obs, reward 0, terminated=False) after every
        # episode end. SAME_STEP restores 0.29 semantics AND supplies
        # infos["final_obs"], without which truncation bootstrapping is impossible.
        autoreset_mode=AutoresetMode.SAME_STEP,
    )
    # The VECTOR stats wrapper puts episode stats at the top level of infos.
    # Do NOT also wrap each sub-env with RecordEpisodeStatistics: you would get
    # "episode" in two places and risk double-counting.
    envs = gym.wrappers.vector.RecordEpisodeStatistics(envs)
    space = envs.single_action_space
    # Discrete -> Categorical policy; 1-D Box -> Gaussian policy. Anything else
    # (MultiDiscrete, Tuple, multi-dimensional Box) has no head implemented in
    # ppo/core.py and must fail loudly rather than produce garbage.
    assert isinstance(space, gym.spaces.Discrete) or (
        isinstance(space, gym.spaces.Box) and len(space.shape) == 1
    ), f"unsupported action space {space}; ppo/core.py implements Discrete and 1-D Box only"
    if args.normalize_obs:
        # Must run AFTER the sub-envs exist. See share_obs_rms for why this is
        # not gym.wrappers.vector.NormalizeObservation.
        share_obs_rms(envs)
    if args.count_bonus > 0.0:
        share_count_table(envs)
    if args.curriculum.enabled:
        share_curriculum(envs)
    return envs


class Logger:
    """TensorBoard + CSV.

    Scalar tag names are kept byte-identical to cleanrl's so that reference runs
    and your runs overlay in a single TensorBoard. The CSVs are the canonical
    source for scripts/plot_curves.py -- EventAccumulator silently downsamples
    once a tag exceeds 1000 points, which is unacceptable for the deliverable.

    WRITE BATCHING. Episode data goes to CSV at full per-episode resolution but
    to TensorBoard as a windowed MEAN once per iteration. GridNav episodes are
    ~3 steps long, so a 500k-step run produces ~119k episodes; one add_scalar
    per episode per tag is ~500k calls, each serialised through SummaryWriter's
    background-writer queue. Measured on 102,400 steps of configs/gridnav_v0:
    96.8s with per-episode writes, 43.5s with them stubbed out -- 55% of wall
    clock. Batching recovers that.

    Nothing downstream loses resolution: plot_curves.py reads the CSV (see its
    module docstring for why), and TensorBoard downsamples past 1000 points
    anyway. It also matches what SB3 does -- `rollout/ep_rew_mean` is already a
    windowed mean, which is what made the two curves comparable in the first
    place.
    """

    #: episode rows buffered before fsync. The rows are in the file either way;
    #: this only bounds how stale `tail -f episodes.csv` can be mid-run.
    CSV_FLUSH_EVERY = 1000

    def __init__(self, args: Args, run_dir: Path):
        self.dir = run_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(str(self.dir))
        self.writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n%s"
            % "\n".join(f"|{k}|{v}|" for k, v in asdict(args).items()),
        )
        save_config(args, self.dir / "config.yaml")
        self.start = time.time()
        self.n_episodes = 0
        self.n_phantom = 0  # zero-length records dropped; see log_step_infos
        # Episode stats awaiting their windowed TensorBoard write.
        self._window: dict[str, list[float]] = {"r": [], "l": [], "s": [], "c": []}
        self._rows_since_flush = 0
        self._last_step = 0
        # Latest curriculum rung, or None when no curriculum is running. A
        # curriculum that never left level 0 and one that reached the top and did
        # not help produce identical return curves, so this is the difference
        # between an explicable null result and an inexplicable one.
        self._curriculum_level: int | None = None

        self._ep_f = open(self.dir / "episodes.csv", "w", newline="")
        self._ep = csv.writer(self._ep_f)
        self._ep.writerow(
            ["global_step", "env_index", "episodic_return", "episodic_length", "is_success", "cost"]
        )
        self._up_f = open(self.dir / "updates.csv", "w", newline="")
        self._up = csv.writer(self._up_f)
        self._up.writerow(
            [
                "global_step", "iteration", "lr", "policy_loss", "value_loss", "entropy",
                "approx_kl", "clipfrac", "explained_variance", "sps",
            ]
        )

    def log_step_infos(self, infos: dict, global_step: int) -> None:
        """Replaces cleanrl ppo.py:210-215, which never fires on gymnasium 1.3.

        With the VECTOR RecordEpisodeStatistics wrapper the payload is a clean
        top-level dict-of-arrays plus a boolean mask:
            infos["episode"]  == {"r": array([...]), "l": array([...]), "t": ...}
            infos["_episode"] == array([True, False, ...])
        """
        self._last_step = global_step
        # Emitted by CurriculumWrapper on every step, so it is available whether
        # or not an episode ended on this one.
        level = infos.get("curriculum_level")
        if level is not None:
            self._curriculum_level = int(np.max(level))
        if "episode" not in infos:
            return
        mask = infos["_episode"]
        if not mask.any():
            return
        idx = np.flatnonzero(mask)
        returns = infos["episode"]["r"][mask]
        lengths = infos["episode"]["l"][mask]

        final = infos.get("final_info", {}) or {}
        # GridNav emits "is_success"; PointMaze (gymnasium-robotics) emits
        # "success". Reading only the first gave a flat-zero success curve on
        # PointMaze -- the project's third missing-series incident, and once
        # again it looked exactly like "the agent never succeeds" rather than
        # like a bug.
        succ = final.get("is_success")
        if succ is None:
            succ = final.get("success")
        # Prefer the accumulated episode cost when EpisodeCostWrapper is in play;
        # fall back to the final step's cost, which is equivalent only while
        # hazard_terminates=True (an episode can then touch lava at most once).
        cost = final.get("episode_cost")
        if cost is None:
            cost = final.get("cost")
        succ = succ[mask] if succ is not None else np.zeros(idx.size, dtype=bool)
        cost = cost[mask] if cost is not None else np.zeros(idx.size, dtype=np.float32)

        # PHANTOM FILTER. Under AutoresetMode.SAME_STEP, gymnasium's vector
        # RecordEpisodeStatistics emits a SECOND, zeroed record (length 0,
        # return 0.0) when an episode ends on the very step after an autoreset.
        # An episode of length zero did not happen. These records live only in
        # the logging path -- they are never in the rollout buffer, so PPO never
        # trained on them -- but averaged into a curve they depressed GridNav-v0
        # by ~13% (0.8375 logged vs 0.9729 real). See RESULTS_EXPLAINED.md V.3.
        real = np.asarray(lengths) > 0
        self.n_phantom += int((~real).sum())
        if not real.any():
            return
        idx, returns, lengths = idx[real], returns[real], lengths[real]
        succ, cost = np.asarray(succ)[real], np.asarray(cost)[real]

        for i, r, ln, s, c in zip(idx, returns, lengths, succ, cost):
            self.n_episodes += 1
            self._ep.writerow([global_step, int(i), float(r), int(ln), int(bool(s)), float(c)])
            self._window["r"].append(float(r))
            self._window["l"].append(float(ln))
            self._window["s"].append(float(bool(s)))
            self._window["c"].append(float(c))

        self._rows_since_flush += int(real.sum())
        if self._rows_since_flush >= self.CSV_FLUSH_EVERY:
            self._ep_f.flush()
            self._rows_since_flush = 0

    def _flush_episode_window(self, global_step: int) -> None:
        """Emit the windowed means and clear. No-op when no episode ended."""
        if not self._window["r"]:
            return
        # Tag names are cleanrl's, byte for byte -- reference runs and ours must
        # overlay in one TensorBoard. Only the aggregation changed.
        self.writer.add_scalar(
            "charts/episodic_return", float(np.mean(self._window["r"])), global_step
        )
        self.writer.add_scalar(
            "charts/episodic_length", float(np.mean(self._window["l"])), global_step
        )
        # Cost is the constraint signal, deliberately kept OUT of the reward --
        # `plot_curves.py --metric cost` and any PPO-Lagrangian work read this.
        # is_success is goal-reaching only; a hazard death is NOT a success.
        self.writer.add_scalar(
            "charts/episodic_cost", float(np.mean(self._window["c"])), global_step
        )
        self.writer.add_scalar(
            "charts/is_success", float(np.mean(self._window["s"])), global_step
        )
        for v in self._window.values():
            v.clear()

    def log_update(self, global_step: int, iteration: int, **kw) -> None:
        self._flush_episode_window(global_step)
        if self._curriculum_level is not None:
            self.writer.add_scalar(
                "charts/curriculum_level", float(self._curriculum_level), global_step
            )
        sps = int(global_step / max(1e-9, time.time() - self.start))
        for key, value in kw.items():
            section = "charts" if key in ("lr",) else "losses"
            name = {"lr": "learning_rate"}.get(key, key)
            self.writer.add_scalar(f"{section}/{name}", value, global_step)
        self.writer.add_scalar("charts/SPS", sps, global_step)
        self._up.writerow(
            [
                global_step, iteration, kw.get("lr"), kw.get("policy_loss"),
                kw.get("value_loss"), kw.get("entropy"), kw.get("approx_kl"),
                kw.get("clipfrac"), kw.get("explained_variance"), sps,
            ]
        )
        self._up_f.flush()

    def close(self) -> None:
        # Episodes that ended after the final log_update() would otherwise be
        # dropped from TensorBoard entirely (they are already in the CSV).
        self._flush_episode_window(self._last_step)
        if self.n_phantom:
            total = self.n_episodes + self.n_phantom
            print(
                f"logger: dropped {self.n_phantom} phantom zero-length episode records "
                f"({100.0 * self.n_phantom / max(1, total):.1f}% of emitted records); "
                f"{self.n_episodes} real episodes logged"
            )
        self.writer.close()
        self._ep_f.close()
        self._up_f.close()


def load_init_checkpoint(agent, envs, path: str) -> dict:
    """Initialise `agent` (and the env's obs statistics) from a checkpoint.

    NEW IN WEEK 3, and deliberately the ONLY change on the PPO side. It runs once,
    before the first rollout, and touches nothing the update loop reads: no loss,
    no advantage, no schedule. PPO after this call is byte-identical to PPO after
    an orthogonal init -- it just starts somewhere else.

    Two things are restored, and the second is the one that is easy to forget:

    1. `state_dict`, with **strict=True**. A non-strict load would silently accept
       a partial match, and the run would report "initialised from BC" while
       starting from a half-random policy.
    2. `obs_rms`. On a `normalize_obs` env the observation statistics ARE part of
       the policy: weights fitted against one normalisation and then fed another
       compute a different function, with no error raised. The BC checkpoint's
       statistics come from its demonstration set; a fresh PPO env starts from
       zero-mean/unit-var and would hand the pretrained network inputs on a
       completely different scale for the first several thousand steps -- exactly
       when the policy is deciding what to do. This is the same class of bug as
       evaluating the SB3 oracle without `vecnormalize.pkl` (-160 -> -1300).

    The statistics stay RUNNING afterwards: they are a starting point, not a
    freeze. `share_obs_rms` has already made every sub-env hold one object, so
    writing through `wrappers[0].obs_rms` updates all of them.
    """
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    agent.load_state_dict(ckpt["state_dict"], strict=True)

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
            f"{path} carries no obs_rms but this run normalises observations; "
            f"the pretrained weights would be fed a different input distribution"
        )
    return ckpt


def save_checkpoint(path: Path, agent, args: Args, global_step: int, obs_rms=None) -> None:
    torch.save(
        {
            "state_dict": agent.state_dict(),
            "args": asdict(args),
            "global_step": global_step,
            # None unless normalize_obs was on. See obs_rms_state.
            "obs_rms": obs_rms,
        },
        path,
    )
