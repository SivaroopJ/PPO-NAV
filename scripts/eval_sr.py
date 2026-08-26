#!/usr/bin/env python
"""Evaluate a PPO-SR checkpoint and report every metric PPO_SR.md section 9 asks for.

`scripts/eval.py` is the project's evaluator and its conventions are followed exactly --
deterministic policy (the Gaussian mean), a fixed evaluation seed, observation statistics
replayed FROZEN from the checkpoint, one JSON per run. What it does not report, and this
adds, is collision rate, path length and final distance to goal.

COLLISION IS MEASURED FROM MuJoCo, NOT INFERRED
-----------------------------------------------
`data.ncon` is the number of active contacts. On PointMaze the ball always rests on the
floor, so `ncon == 1` is the no-collision state and `ncon > 1` means the ball is touching
a wall. That is exact. A geometric proxy -- distance to the nearest wall box below the
ball radius -- is recorded alongside it at 0.11; the two agree on 96.8% of steps in a
random rollout, and the difference is grazing contacts the proxy counts and the solver
does not. Both are reported so a reader can see which definition a number came from,
following the `oracle_metric` provenance convention in `scripts/eval.py`.

Two rates are reported because they answer different questions:
  collision_step_rate  -- fraction of STEPS in wall contact ("how much does it scrape?")
  collision_ep_rate    -- fraction of EPISODES with any contact ("does it ever hit?")

    python scripts/eval_sr.py --checkpoint runs/<run>/model.pt --episodes 500
    python scripts/eval_sr.py --runs 'runs/*sr_hard_*' --episodes 500
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gymnasium as gym  # noqa: E402

from ppo.core import ActorCritic  # noqa: E402

BALL_CONTACT = 0.11  # ball radius (~0.095 measured) plus a hair


class _ObsNormalizer:
    """Replay the checkpoint's observation statistics, frozen. Copied in behaviour from
    `scripts/eval.py::_ObsNormalizer` -- same epsilon, same +-10 clip. Without it a
    normalised policy is fed raw observations, which CLAUDE.md records turning a -160
    oracle into a -1300 one."""

    def __init__(self, rms: dict | None):
        self.rms = rms

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self.rms is None:
            return obs.astype(np.float32)
        mean, var = np.asarray(self.rms["mean"]), np.asarray(self.rms["var"])
        return np.clip((obs - mean) / np.sqrt(var + 1e-8), -10.0, 10.0).astype(np.float32)


def evaluate(checkpoint: Path, episodes: int, seed: int, deterministic: bool = True,
             config: str | None = None, env_kwargs_override: dict | None = None) -> dict:
    import gymnasium_robotics

    from envs.adapters import adapt_observations
    from envs.continuous_constraints import _wall_boxes, signed_distance

    gym.register_envs(gymnasium_robotics)
    ckpt = torch.load(checkpoint, weights_only=False)
    a = ckpt["args"]

    env_id, env_kwargs = a["env_id"], dict(a["env_kwargs"])
    if env_kwargs_override:
        # Used by scripts/eval_bank.py to walk a whole split. Scoring a policy on
        # geometry it did not train on is the POINT there, so this is explicit and
        # recorded in the output rather than inferred.
        env_kwargs = dict(env_kwargs_override)
    if config:
        # A checkpoint that does not name its own maze -- or one being deliberately
        # scored on a DIFFERENT maze (transfer) -- takes the task from a config
        # instead. Printed, never silent: evaluating a policy on geometry it was not
        # trained on is a legitimate experiment and an easy accident, and the two
        # must not look alike in the output.
        import yaml
        raw = yaml.safe_load(Path(config).read_text())
        env_id = raw.get("env_id", env_id)
        env_kwargs = raw.get("env_kwargs", env_kwargs)
        print(f"  [--config {config}] task overridden -> {env_id} "
              f"maze={raw.get('maze', '?')}")
    _inner = gym.make(env_id, **env_kwargs)
    _lid = a.get("lidar") or {}
    if _lid.get("enabled"):
        from envs.lidar import LidarConfig, LidarObservationWrapper

        _inner = LidarObservationWrapper(_inner, LidarConfig(**_lid))
    env = adapt_observations(_inner)
    obs_dim = int(np.prod(env.observation_space.shape))
    n_act = env.action_space.shape[0]
    agent = ActorCritic(obs_dim, n_act, continuous=True)
    agent.load_state_dict(ckpt["state_dict"])
    agent.eval()

    rms = ckpt.get("obs_rms")
    if a.get("normalize_obs") and rms is None:
        raise ValueError(f"{checkpoint} was trained with normalize_obs but stores no obs_rms")
    norm = _ObsNormalizer(rms)

    u = env.unwrapped
    walls = _wall_boxes(u.maze)
    delta = float(a.get("sr", {}).get("delta", 0.45))

    torch.manual_seed(seed)   # sampling eval moves success rates by up to 0.048 otherwise
    rows = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + 10_000 + ep)
        goal = np.asarray(u.goal, float).copy()
        prev = np.asarray(u.data.qpos[:2], float).copy()
        ret = path = 0.0
        contacts_mujoco = contacts_geom = steps = 0
        # MINIMUM OBSTACLE CLEARANCE. The signed distance is already computed every
        # step for the geometric collision proxy, so tracking its per-episode minimum
        # is free. It is reported because a collision RATE is a threshold crossing and
        # therefore blind above the threshold: two policies that never touch a wall can
        # differ by a factor of three in how close they come, and that margin is
        # exactly what a demonstration-initialised policy is supposed to buy.
        min_clear = float("inf")
        clear_sum = 0.0
        done = False
        while not done:
            act = agent.act(norm(obs), deterministic=deterministic)
            obs, r, term, trunc, _ = env.step(np.asarray(act, np.float32))
            xy = np.asarray(u.data.qpos[:2], float)
            ret += float(r)
            path += float(np.linalg.norm(xy - prev))
            prev = xy.copy()
            sd = float(signed_distance(xy, walls))
            min_clear = min(min_clear, sd)
            clear_sum += sd
            contacts_mujoco += int(u.data.ncon > 1)
            contacts_geom += int(sd <= BALL_CONTACT)
            steps += 1
            done = term or trunc
        d_final = float(np.linalg.norm(prev - goal))
        rows.append(dict(
            ret=ret, length=steps, success=float(d_final <= delta), d_final=d_final,
            path=path, coll_steps=contacts_mujoco / steps,
            coll_steps_geom=contacts_geom / steps, coll_any=float(contacts_mujoco > 0),
            min_clear=min_clear, mean_clear=clear_sum / steps,
        ))
    env.close()

    def agg(key):
        v = np.array([r[key] for r in rows], float)
        return float(v.mean()), float(v.std())

    out = {
        "checkpoint": str(checkpoint),
        "env_id": a["env_id"],
        "maze": a.get("maze", ""),
        "reward_mode": a.get("sr", {}).get("reward_mode", ""),
        "seed_trained": a.get("seed"),
        "global_step": ckpt.get("global_step"),
        "episodes": episodes,
        "eval_seed": seed,
        "deterministic": deterministic,
        "collision_metric": "mujoco data.ncon > 1 (the ball-floor contact is ncon == 1)",
        "delta": delta,
    }
    for name, key in [
        ("return", "ret"), ("length", "length"), ("success_rate", "success"),
        ("final_distance", "d_final"), ("path_length", "path"),
        ("collision_step_rate", "coll_steps"),
        ("collision_step_rate_geom", "coll_steps_geom"),
        ("collision_ep_rate", "coll_any"),
        ("min_clearance", "min_clear"), ("mean_clearance", "mean_clear"),
    ]:
        m, s = agg(key)
        out[f"mean_{name}" if name not in ("success_rate",) else name] = m
        out[f"std_{name}"] = s
    mc = np.array([r["min_clear"] for r in rows], float)
    out["min_clearance_deciles"] = [float(v) for v in np.percentile(mc, np.arange(0, 101, 10))]
    out["env_id_evaluated"] = env_id
    out["config_override"] = config or ""
    out["env_kwargs_overridden"] = bool(env_kwargs_override)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--runs", default=None, help="glob of run dirs; evaluates each model.pt")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sampling", action="store_true", help="sample instead of the mean")
    ap.add_argument("--out-name", default="eval_sr.json")
    ap.add_argument("--config", default=None,
                    help="YAML supplying env_id/env_kwargs, overriding the checkpoint's. "
                         "Needed for a BC checkpoint that names no maze, and for "
                         "deliberate transfer evaluation.")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    targets = []
    if a.checkpoint:
        targets.append(Path(a.checkpoint))
    if a.runs:
        targets += [Path(d) / "model.pt" for d in sorted(glob.glob(a.runs))]
    if not targets:
        ap.error("pass --checkpoint or --runs")

    for ck in targets:
        if not ck.exists():
            print(f"skip (no checkpoint): {ck}")
            continue
        res = evaluate(ck, a.episodes, a.seed, deterministic=not a.sampling,
                       config=a.config)
        (ck.parent / a.out_name).write_text(json.dumps(res, indent=2))
        if not a.quiet:
            print(
                f"{res['maze']:<7} {res['reward_mode']:<18} seed {res['seed_trained']}  "
                f"success {res['success_rate']:.3f}  ret {res['mean_return']:+.3f}  "
                f"len {res['mean_length']:.1f}  d_final {res['mean_final_distance']:.3f}  "
                f"path {res['mean_path_length']:.2f}  "
                f"coll_step {res['mean_collision_step_rate']:.3f}  "
                f"coll_ep {res['mean_collision_ep_rate']:.3f}  "
                f"minclr {res['mean_min_clearance']:.3f}"
            )


if __name__ == "__main__":
    main()
