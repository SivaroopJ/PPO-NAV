"""Evaluate a policy. GIVEN — you do not need to edit this.

One script covers the random baseline, your trained checkpoint and an SB3
checkpoint, deliberately: the three numbers are only comparable if they come
from identical measurement code. A separate `random_baseline.py` would drift
within a day.

    python scripts/eval.py --policy random --env-id GridNav-v0 --episodes 2000 \
                           --out-json runs/random_baseline.json
    python scripts/eval.py --policy checkpoint --checkpoint runs/<run>/model.pt --deterministic
    python scripts/eval.py --policy sb3 --checkpoint runs/sb3__GridNav-v0__1/model.zip

Uses a single (non-vectorised) env: evaluation is cheap, and it keeps every
autoreset subtlety out of the reported numbers.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import gymnasium as gym
import numpy as np
import tyro

import sys

# This repo's packages must win over the editable install, which points at
# whichever checkout ran `make setup`. `python -m ppo.train` puts CWD on the path
# and is unaffected, but `python scripts/eval.py` puts scripts/ there instead and
# then falls through to site-packages -- so a script run inside a git worktree
# silently imported ANOTHER branch's envs/. That surfaced as
# "GridNavConfig.__init__() got an unexpected keyword argument 'goal_move_mode'"
# and failed every evaluation on two branches at once.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import envs  # noqa: F401  -- registers GridNav-v0
from envs.adapters import adapt_observations
from envs.continuous_constraints import ContinuousConstraintConfig
from envs.grid_nav import GridNavConfig
from envs.wrappers import EpisodeCostWrapper
from ppo.config import coerce_env_kwargs


@dataclass
class EvalArgs:
    policy: Literal["checkpoint", "random", "sb3"] = "checkpoint"
    checkpoint: str | None = None
    env_id: str = "GridNav-v0"
    env: GridNavConfig = field(default_factory=GridNavConfig)
    episodes: int = 500
    seed: int = 0
    deterministic: bool = False
    """argmax instead of sampling. Use for the headline number and for video."""
    out_json: str | None = None
    torch_threads: int = 2
    quiet: bool = False
    cconstraint: ContinuousConstraintConfig = field(
        default_factory=ContinuousConstraintConfig
    )
    """Continuous soft constraints. Taken from the checkpoint for
    --policy checkpoint, and from --config-env for the random baseline, so the
    baseline is measured on the SAME constrained task the policy trained on."""
    env_kwargs: dict = field(default_factory=dict)
    """gym.make kwargs for non-GridNav envs, e.g. {'continuing_task': False}.
    Taken from the checkpoint for --policy checkpoint; pass explicitly for
    --policy random / sb3 so the baseline matches the trained setting."""
    sb3_algo: Literal["ppo", "sac"] = "ppo"
    """Which stable-baselines3 algorithm class to load for --policy sb3.
    Defaults to "ppo" so every existing invocation is unchanged. Architecture A
    (scripts/train_sac_her.py) writes a SAC model, and SAC.load cannot read a
    PPO zip or vice versa -- the class has to match what was saved."""
    config_env: str | None = None
    """A training YAML whose env block supplies the environment settings.

    A random baseline is only a baseline if it is measured on the SAME env the
    policy trained on -- RESULTS.md's 0.177 is a 5x5 v0 number and means nothing
    against an 8x8 constrained config. Pointing at the training config removes
    the chance to transcribe a dozen `--env.*` flags wrongly."""


def _build_env(args: EvalArgs, env_cfg: dict, env_kwargs: dict | None = None,
               flatten: bool = True) -> gym.Env:
    """`flatten=False` returns the raw Dict observation.

    Our PPO needs the flattened Box, so that is the default and every existing
    caller is unchanged. SB3's `MultiInputPolicy` -- which Architecture A uses,
    because HER needs achieved_goal/desired_goal as separate keys -- needs the
    Dict, and refuses to load against a flattened space. Everything downstream
    of this reads position from `env.unwrapped.data.qpos` and cost/success from
    `info`, not from the observation, so both shapes score identically.
    """
    if args.env_id.startswith("PointMaze") or args.env_id.startswith("AntMaze"):
        import gymnasium_robotics

        gym.register_envs(gymnasium_robotics)
    kwargs = (
        env_cfg
        if args.env_id.startswith("GridNav")
        else coerce_env_kwargs(dict(env_kwargs or {}))
    )
    if args.env_id.startswith("GridNav") and kwargs.get("shaping"):
        # EVALUATE ON THE TASK'S OWN REWARD. Potential-based shaping adds
        # gamma*Phi(s') - Phi(s) to every step, which telescopes to about
        # -Phi(s_0) = +shortest_path over an episode -- roughly +5.4 on these 8x8
        # configs. Left on, `mean_return` came back as 5.54 against an oracle of
        # 0.95, i.e. an "optimality" of 5.86, and the shaped runs were silently
        # incomparable with every unshaped one. Success and cost were never
        # affected.
        #
        # Turning it off is not a workaround, it is the definition: Ng et al.
        # (1999) guarantee the shaped MDP has the SAME optimal policy, so the
        # quantity a shaped run should be judged on is the unshaped return. The
        # shaping is a training device and does not belong in the measurement.
        kwargs = {**kwargs, "shaping": False}
    env = gym.make(args.env_id, **kwargs)
    # Same wrapper order as ppo/utils.py::make_env -- innermost, before the
    # observation adapter, so it still sees the Dict observation. A constrained
    # policy MUST be evaluated on its constrained task; without this the run
    # would be scored on the unconstrained env and every cost would read 0.
    if args.cconstraint.enabled:
        from dataclasses import replace

        from envs.continuous_constraints import ContinuousConstraintWrapper

        cc = args.cconstraint
        if cc.shape == "potential":
            # Same rule as the GridNav block above, for the same reason.
            # `gamma*Phi(s') - Phi(s)` telescopes to `-Phi(s_0)` over an episode,
            # so leaving it on inflates `mean_return` by a policy-independent
            # constant and makes shaped runs silently incomparable with unshaped
            # ones. Ng et al. guarantee the shaped MDP shares the optimal policy,
            # so the unshaped return is the quantity to judge on.
            #
            # `cost_only` is the correct off-switch rather than `binary`: both it
            # and `potential` contribute exactly 0.0 to `penalty_at`, so this
            # disables the shaping term and changes nothing else. Success and
            # cost are unaffected either way.
            cc = replace(cc, shape="cost_only")
        env = ContinuousConstraintWrapper(env, cc)
        env = EpisodeCostWrapper(env)
    return adapt_observations(env) if flatten else env


def _wall_boxes_of(env) -> np.ndarray | None:
    """Maze wall rectangles as (n, 4) xmin/ymin/xmax/ymax, or None if not a maze."""
    maze = getattr(env.unwrapped, "maze", None)
    if maze is None:
        return None
    grid = np.asarray(maze.maze_map)
    s = maze.maze_size_scaling
    out = []
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            if grid[r, c] == 1:
                x, y = maze.cell_rowcol_to_xy(np.array([r, c]))
                out.append([x - s / 2, y - s / 2, x + s / 2, y + s / 2])
    return np.asarray(out, dtype=np.float64).reshape(-1, 4)


def _dist_to_walls(env, boxes: np.ndarray) -> float:
    xy = np.asarray(env.unwrapped.data.qpos[:2], dtype=np.float64)
    dx = np.maximum(np.maximum(boxes[:, 0] - xy[0], xy[0] - boxes[:, 2]), 0.0)
    dy = np.maximum(np.maximum(boxes[:, 1] - xy[1], xy[1] - boxes[:, 3]), 0.0)
    return float(np.min(np.hypot(dx, dy)))


def _checkpoint_obs_rms(ckpt: dict) -> dict | None:
    """The observation statistics in a checkpoint, whichever shape they are in.

    Checkpoints written before share_obs_rms() stored a LIST, one entry per
    sub-env, because each env kept its own statistics; those runs are read back
    using env 0's, which is what they were saved as. Current checkpoints store a
    single shared dict.
    """
    rms = ckpt.get("obs_rms")
    if isinstance(rms, list):
        return rms[0] if rms else None
    return rms


class _ObsNormalizer:
    """Replays a checkpoint's frozen observation statistics.

    Evaluation must apply the SAME transform training applied, or the policy is
    being asked about inputs it never saw. Frozen, not running: evaluation must
    not update the statistics, or the first few episodes score differently from
    the last few. Mirrors gymnasium's NormalizeObservation, plus the +-10 clip.
    """

    def __init__(self, rms: dict, epsilon: float = 1e-8):  # SB3 uses 1e-8 too
        self.mean = np.asarray(rms["mean"], dtype=np.float64)
        self.var = np.asarray(rms["var"], dtype=np.float64)
        self.epsilon = epsilon

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        z = (np.asarray(obs, dtype=np.float64) - self.mean) / np.sqrt(self.var + self.epsilon)
        return np.clip(z, -10.0, 10.0).astype(np.float32)


def evaluate(args: EvalArgs) -> dict:
    import torch

    torch.set_num_threads(args.torch_threads)
    # The SAMPLING policy draws its actions from torch's global generator. Left
    # unseeded, `--policy checkpoint` without `--deterministic` gives a
    # different answer every time it is run: re-evaluating the week-2 sweep
    # moved success rates by up to 0.048 with nothing but the RNG changing,
    # which is larger than several of the effects that table reports. Sampling
    # is the HEADLINE metric on any blocking-constraint config
    # (RESULTS_CONSTRAINTS.md section 3), so it has to be reproducible.
    torch.manual_seed(args.seed)

    env_cfg = asdict(args.env)
    env_kwargs: dict = {}
    normalize = None
    policy_fn = None

    if args.policy == "checkpoint":
        if not args.checkpoint:
            raise SystemExit("--checkpoint is required for --policy checkpoint")
        from ppo.core import ActorCritic

        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        saved = ckpt["args"]
        # Evaluate on what it was TRAINED on unless explicitly overridden --
        # silently evaluating a 5x5 policy on 8x8 would be a plausible-looking lie.
        if saved.get("env_id", "").startswith("GridNav"):
            env_cfg = {**saved.get("env", {}), **_explicit_env_overrides()}
        env_kwargs = saved.get("env_kwargs", {}) or {}
        # Restore the constraint the policy TRAINED under. Without this a
        # constrained checkpoint is evaluated on the bare env, every cost reads
        # 0.0, and the arm looks free of violations because it was never charged.
        if saved.get("cconstraint"):
            args.cconstraint = ContinuousConstraintConfig(**saved["cconstraint"])
        args.env_id = saved.get("env_id", args.env_id)
        env = _build_env(args, env_cfg, env_kwargs)

        continuous = isinstance(env.action_space, gym.spaces.Box)
        n_actions = (
            int(env.action_space.shape[0]) if continuous else int(env.action_space.n)
        )
        agent = ActorCritic(
            int(np.prod(env.observation_space.shape)), n_actions, continuous=continuous
        )
        agent.load_state_dict(ckpt["state_dict"])
        agent.eval()

        # Restore the observation statistics the policy was trained under. A
        # checkpoint from before this existed has no "obs_rms" key; a run with
        # normalize_obs=False stores None. Both mean "no transform".
        rms = _checkpoint_obs_rms(ckpt)
        if rms is not None:
            normalize = _ObsNormalizer(rms)
        elif saved.get("normalize_obs"):
            raise SystemExit(
                "checkpoint was trained with normalize_obs=True but carries no obs_rms; "
                "evaluating it would silently score a different function"
            )

        if continuous:
            low, high = env.action_space.low, env.action_space.high
            # The env clips anyway; doing it here keeps the recorded action and
            # the executed action identical, which matters for video.
            policy_fn = lambda obs: np.clip(  # noqa: E731
                agent.act(obs, deterministic=args.deterministic), low, high
            )
        else:
            policy_fn = lambda obs: int(  # noqa: E731
                agent.act(obs, deterministic=args.deterministic)
            )

    elif args.policy == "sb3":
        if not args.checkpoint:
            raise SystemExit("--checkpoint is required for --policy sb3")
        from stable_baselines3 import PPO, SAC

        env = _build_env(args, env_cfg, args.env_kwargs,
                         flatten=args.sb3_algo != "sac")
        algo = {"ppo": PPO, "sac": SAC}[args.sb3_algo]
        # SAC trained with HerReplayBuffer refuses to load without an env
        # ("You must pass an environment when using `HerReplayBuffer`"), because
        # the replay buffer needs the observation/goal spaces to rebuild itself.
        # Passed only on the SAC path so the PPO path stays byte-identical.
        model = (algo.load(args.checkpoint, env=env, device="cpu")
                 if args.sb3_algo == "sac"
                 else algo.load(args.checkpoint, device="cpu"))

        # SB3 stores observation statistics in VecNormalize, NOT in the model
        # zip. Evaluating without them feeds the policy raw observations it
        # never trained on -- the same trap as our obs_rms, and it makes the
        # oracle look broken. train_sb3.py writes vecnormalize.pkl beside the
        # model whenever normalisation was on.
        vecnorm = Path(args.checkpoint).with_name("vecnormalize.pkl")
        if vecnorm.exists():
            import pickle

            with open(vecnorm, "rb") as fh:
                saved = pickle.load(fh)
            if getattr(saved, "norm_obs", False):
                normalize = _ObsNormalizer(
                    {"mean": saved.obs_rms.mean, "var": saved.obs_rms.var},
                    epsilon=saved.epsilon,
                )
        if isinstance(env.action_space, gym.spaces.Box):
            policy_fn = lambda obs: model.predict(  # noqa: E731
                obs, deterministic=args.deterministic
            )[0]
        else:
            policy_fn = lambda obs: int(  # noqa: E731
                model.predict(obs, deterministic=args.deterministic)[0]
            )

    else:  # random
        env = _build_env(args, env_cfg, args.env_kwargs)
        env.action_space.seed(args.seed)
        policy_fn = lambda obs: env.action_space.sample()  # noqa: E731

    returns, lengths, successes, costs, optimal = [], [], [], [], []
    oracle_src: set[str] = set()  # provenance: which distance the oracle used
    # CLEARANCE PROFILE. Stage 1's wedge run reached 0.4% steps-inside-region and
    # was still a failure -- it had pinned itself to the OPPOSITE wall (median
    # wall distance 0.315 -> 0.103, hugging 16.9% -> 90.9%). None of success,
    # cost, return or length showed that; it took watching the rollouts. These
    # two make the pathology a number, so it is caught automatically next time.
    wall_d: list[float] = []
    wall_boxes = _wall_boxes_of(env)
    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        # Shortest-path return is computable in closed form from the initial
        # distance -- that is the ceiling this policy is measured against.
        #
        # It must be the distance a LEGAL path actually walks. `manhattan` goes
        # straight through walls and forbidden regions, so on every constrained
        # config it names a ceiling no policy can reach and inflates the
        # magnitude of `optimality` by an unknown amount. `shortest_path` is the
        # BFS distance over `walls | permanent_blockers()`; -1 means the goal is
        # unreachable at all (only possible from walls), and a checkpoint
        # evaluated before that key existed has no `shortest_path` -- both fall
        # back to `manhattan` so old runs still produce a number.
        d0 = info.get("shortest_path")
        if d0 is None or d0 < 0:
            d0 = info.get("manhattan")
            oracle_src.add("manhattan")
        else:
            oracle_src.add("shortest_path")
        total, cost, steps, done, success = 0.0, 0.0, 0, False, False
        while not done:
            obs, reward, terminated, truncated, info = env.step(
                policy_fn(normalize(obs) if normalize else obs)
            )
            total += float(reward)
            cost += float(info.get("cost", 0.0))
            steps += 1
            # GridNav reports is_success; PointMaze reports success. Either may
            # be true on an intermediate step and false at the end (PointMaze
            # under continuing_task keeps going after a goal), so latch it.
            success |= bool(info.get("is_success", info.get("success", False)))
            if wall_boxes is not None:
                wall_d.append(_dist_to_walls(env, wall_boxes))
            done = terminated or truncated
        returns.append(total)
        lengths.append(steps)
        successes.append(success)
        costs.append(cost)
        if d0 is not None:
            cfg = env.unwrapped.cfg
            optimal.append(cfg.goal_reward + cfg.step_penalty * d0)

    n = len(returns)
    out = {
        "policy": args.policy,
        "checkpoint": args.checkpoint,
        "env_id": args.env_id,
        "env": env_cfg,
        "episodes": n,
        "seed": args.seed,
        "deterministic": args.deterministic,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "sem_return": float(np.std(returns) / np.sqrt(n)),
        "mean_length": float(np.mean(lengths)),
        "success_rate": float(np.mean(successes)),
        "mean_cost": float(np.mean(costs)),
    }
    if wall_d:
        w = np.asarray(wall_d)
        out["median_wall_distance"] = float(np.median(w))
        out["frac_steps_hugging_wall"] = float((w < 0.15).mean())
    if optimal:
        out["oracle_mean_return"] = float(np.mean(optimal))
        out["optimality_ratio"] = out["mean_return"] / out["oracle_mean_return"]
        out["oracle_metric"] = "+".join(sorted(oracle_src))

    env.close()
    return out


def _explicit_env_overrides() -> dict:
    """Only env fields the user actually typed on the CLI override the
    checkpoint's stored config (that IS the generalization experiment)."""
    import sys

    typed = {}
    for i, tok in enumerate(sys.argv):
        if tok.startswith("--env."):
            key = tok[len("--env.") :].replace("-", "_").split("=")[0]
            raw = tok.split("=", 1)[1] if "=" in tok else sys.argv[i + 1]
            try:
                typed[key] = int(raw)
            except ValueError:
                try:
                    typed[key] = float(raw)
                except ValueError:
                    typed[key] = raw
    return typed


def _apply_config_env(args: EvalArgs) -> EvalArgs:
    """Fill `env_id` / `env` / `env_kwargs` from a training config's YAML."""
    if not args.config_env:
        return args
    from ppo.config import parse_args as parse_train_args

    train = parse_train_args(["--config", args.config_env])
    args.env_id = train.env_id
    args.env = train.env
    args.cconstraint = train.cconstraint
    if train.env_kwargs:
        args.env_kwargs = dict(train.env_kwargs)
    return args


def main() -> None:
    args = _apply_config_env(tyro.cli(EvalArgs))
    result = evaluate(args)
    if not args.quiet:
        oracle = (
            f"  optimality={result['optimality_ratio']:.3f}"
            if "optimality_ratio" in result
            else ""
        )
        print(
            f"{result['policy']:<10} {result['env_id']}  n={result['episodes']}\n"
            f"  return={result['mean_return']:.4f} +/- {result['std_return']:.4f} "
            f"(sem {result['sem_return']:.4f})\n"
            f"  success={result['success_rate']:.3f}  length={result['mean_length']:.2f}  "
            f"cost={result['mean_cost']:.3f}{oracle}"
        )
    if args.out_json:
        path = Path(args.out_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2))
        print(f"  -> {path}")


if __name__ == "__main__":
    main()
