#!/usr/bin/env python
"""Generate demonstration datasets with the geometric planner.

Week 3 Phase 1.

    python scripts/gen_demos.py --env-id PointMaze_Medium-v3 --episodes 500 --mode expert
    python scripts/gen_demos.py --config configs/pointmaze_c_wedge.yaml --episodes 300 --mode blind
    python scripts/gen_demos.py --config configs/pointmaze_c_wedge.yaml --episodes 900 --mode mixed

MODES -- each answers a different question the brief asks (sections 7 and 16)

  expert   Constraint-AWARE planner. Near-optimal, high-clearance, zero-cost
           trajectories. This is Dataset A.

  blind    Constraint-BLIND planner in a CONSTRAINED env: it routes as if the
           forbidden regions were not there, so it reaches the goal while
           violating along the way. This is the cleanest source of Dataset B --
           the brief explicitly asks for "trajectories that reach the goal but
           violate constraints along the way", and a blind expert produces
           exactly that rather than the undirected garbage a random policy gives.

  noisy    Aware planner plus Gaussian action noise. Produces near-optimal
           trajectories, occasional violations, and -- because the planner
           replans from wherever the noise pushed the ball -- genuine RECOVERY
           behaviour. This is what makes the dataset teach "how to get back",
           which a purely optimal dataset cannot.

  detour   Aware planner routed VIA a point inside a forbidden region, then on to
           the goal. Action noise turns out to be useless for generating failure
           diversity -- the PD controller simply corrects it, so even sigma = 1.5
           (wider than the whole action range) leaves the violation rate at 1.3%
           and only makes episodes longer. A deliberate detour is what actually
           produces the section 7 varieties that nothing else covers: a LATE
           violation (mid-episode, not at reset) followed by genuine RECOVERY
           back onto a legal route.

  mixed    expert + blind + noisy + detour, concatenated. Dataset C.

Episodes are labelled A/B/C at write time from what actually happened, never from
the mode that requested them: a `blind` episode whose route happened to miss every
region is a legitimate A, and an `expert` episode that began inside a region
(possible -- see below) is not.

UNAVOIDABLE-COST EPISODES
PointMaze jitters reset and goal by up to `position_noise_range` = 0.25 about the
cell centre, while `ContinuousConstraintWrapper` validates only the centre. On the
wedge geometry 16.2% of resets begin inside a forbidden region and 12.2% of goals
lie inside one, so those episodes carry a cost floor no policy can beat. They are
flagged per episode (`start_inside`, `goal_inside`) and excluded from Dataset A by
`DemoDataset.positive_only()`. See MD_files/week3/PLANNER.md section 6.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gymnasium as gym  # noqa: E402

from bc.dataset import DatasetMetadata, DemoDataset, EpisodeRecord  # noqa: E402
from envs.adapters import adapt_observations  # noqa: E402
from envs.continuous_constraints import (  # noqa: E402
    ContinuousConstraintConfig,
    ContinuousConstraintWrapper,
    _wall_boxes,
    inside_any,
    resolve_boxes,
    signed_distance,
)
from envs.planner import ControllerConfig, MazePlanner, PlannerConfig, PlannerPolicy  # noqa: E402


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def build_env(env_id: str, cconstraint: ContinuousConstraintConfig, env_kwargs: dict,
              lidar=None):
    import gymnasium_robotics  # noqa: F401

    gym.register_envs(gymnasium_robotics)
    base = gym.make(env_id, **env_kwargs)
    maze = base.unwrapped.maze
    inner = base
    if cconstraint.enabled:
        inner = ContinuousConstraintWrapper(base, cconstraint)
    # Wrapper ORDER must match ppo/utils.py::make_env exactly, or the demonstrations are
    # recorded in a different observation than PPO will feed the cloned policy -- a bug
    # that raises nothing and simply makes BC describe the wrong function.
    if lidar is not None and lidar.enabled:
        from envs.lidar import LidarObservationWrapper

        inner = LidarObservationWrapper(inner, lidar)
    return adapt_observations(inner), maze


class DetourPolicy:
    """Aware planner sent through a forbidden region on the way to the goal.

    Two phases: steer to a via-point sampled inside a forbidden box, then release
    to the real goal. The underlying controller is unchanged, so the trajectory
    is a competent one that happens to pass somewhere it should not -- which is
    what makes it a useful negative example. A random walk through the region
    would confound "this action was unsafe" with "this action was incompetent".
    """

    POS, GOAL, VEL = PlannerPolicy.POS, PlannerPolicy.GOAL, PlannerPolicy.VEL

    def __init__(self, planner_aware, planner_blind, cfg, boxes, rng,
                 arrive: float = 0.3, max_detour_steps: int = 120):
        # TWO planners, and the split is load-bearing. The AWARE planner excludes
        # forbidden boxes from its free set, so it cannot route TO a point inside
        # one -- asked to, it stalls just outside and the phase never advances,
        # which timed out 68% of episodes. The BLIND planner goes in; the AWARE
        # one brings it back out legally. That is also the behaviour worth
        # demonstrating: enter, then recover on a legal route.
        self.go_in = PlannerPolicy(planner_blind, cfg)
        self.come_back = PlannerPolicy(planner_aware, cfg)
        self.blind_planner = planner_blind
        self.boxes, self.rng, self.arrive = boxes, rng, arrive
        self.max_detour_steps = max_detour_steps
        self.via = None
        self.phase = 0
        self.k = 0

    def reset(self):
        self.go_in.reset()
        self.come_back.reset()
        self.via, self.phase, self.k = None, 0, 0

    def _sample_via(self, planner):
        """A point inside a forbidden box that is still reachable free space --
        the box may overlap wall interior, which is unreachable."""
        for _ in range(200):
            b = self.boxes[self.rng.integers(len(self.boxes))]
            p = np.array([self.rng.uniform(b[0], b[2]), self.rng.uniform(b[1], b[3])])
            r, c = planner.to_cell(p)
            if planner.wall_clearance[r, c] >= planner.cfg.ball_radius:
                return p
        return None

    def act(self, obs, deterministic: bool = True):
        obs = np.asarray(obs, float).reshape(-1)
        if self.via is None and self.phase == 0:
            self.via = self._sample_via(self.blind_planner)
            if self.via is None:
                self.phase = 1
        if self.phase == 0:
            self.k += 1
            reached = np.linalg.norm(obs[self.POS] - self.via) < self.arrive
            # The step budget is a safety valve, not a nicety: without it an
            # unreachable via-point hangs the episode at the time limit and the
            # dataset fills with timeouts instead of recoveries.
            if reached or self.k > self.max_detour_steps:
                self.phase = 1
                self.come_back.reset()
            else:
                spoof = obs.copy()
                spoof[self.GOAL] = self.via
                return self.go_in.act(spoof)
        return self.come_back.act(obs)


def rollout(env, maze, policy, boxes, walls, seed: int, ep_id: int, noise: float, rng):
    obs, _ = env.reset(seed=seed)
    policy.reset()
    rows = []
    start_inside = bool(inside_any(obs[PlannerPolicy.POS], boxes)) if boxes.size else False
    goal_inside = bool(inside_any(obs[PlannerPolicy.GOAL], boxes)) if boxes.size else False
    term = trunc = False
    t = 0
    total_cost = total_reward = 0.0
    while not (term or trunc):
        action = policy.act(obs)
        if noise > 0:
            # Clip AFTER adding noise: the stored action must be the one the env
            # actually received, or the BC target describes a different event.
            action = np.clip(action + rng.normal(0, noise, size=action.shape), -1, 1)
            action = action.astype(np.float32)
        nxt, reward, term, trunc, info = env.step(action)
        cost = float(info.get("cost", 0.0))
        rows.append(
            dict(
                obs=obs.copy(),
                action=np.asarray(action, np.float32),
                next_obs=nxt.copy(),
                reward=float(reward),
                done=bool(term),
                truncated=bool(trunc),
                cost=cost,
                violation=bool(info.get("violation", False)),
                episode_id=ep_id,
                timestep=t,
                success=False,  # filled in below, once the outcome is known
                constraint_sd=(
                    float(signed_distance(nxt[PlannerPolicy.POS], boxes))
                    if boxes.size
                    else float("inf")
                ),
                wall_sd=float(signed_distance(nxt[PlannerPolicy.POS], walls)),
            )
        )
        total_cost += cost
        total_reward += float(reward)
        obs = nxt
        t += 1

    success = bool(term)
    for r in rows:
        r["success"] = success
    if success and total_cost == 0.0 and not (start_inside or goal_inside):
        label = "A"
    elif total_cost > 0.0:
        label = "B"
    else:
        label = "C"
    rec = EpisodeRecord(
        episode_id=ep_id,
        length=t,
        success=success,
        total_cost=total_cost,
        total_reward=total_reward,
        label=label,
        start_inside=start_inside,
        goal_inside=goal_inside,
        seed=seed,
    )
    return rows, rec


def generate(args) -> DemoDataset:
    from envs.lidar import LidarConfig

    cc = ContinuousConstraintConfig()
    lidar = LidarConfig()
    env_kwargs = {"continuing_task": False}
    if args.config:
        raw = yaml.safe_load(Path(args.config).read_text())
        if raw.get("cconstraint"):
            cc = ContinuousConstraintConfig(**raw["cconstraint"])
        if raw.get("lidar"):
            lidar = LidarConfig(**raw["lidar"])
        env_kwargs = raw.get("env_kwargs", env_kwargs)
        env_id = args.env_id or raw["env_id"]
    else:
        env_id = args.env_id
    # A single maze may be overridden from the bank, so one config can generate
    # demonstrations for every map in it without a config file per map.
    if getattr(args, "maze_name", None):
        from ppo_sr.test_mazes import maze_map as _bank_map

        env_kwargs = {**env_kwargs, "maze_map": _bank_map(args.maze_name)}
    if not env_id:
        raise SystemExit("need --env-id or --config")

    env, maze = build_env(env_id, cc, env_kwargs, lidar=lidar)
    walls = _wall_boxes(maze)
    boxes = resolve_boxes(cc, maze) if cc.enabled else np.zeros((0, 4))

    pcfg = PlannerConfig(clearance_weight=args.clearance_weight,
                         prefer_clearance=getattr(args, "prefer_clearance", 0.35))
    ccfg = ControllerConfig(speed=args.speed, lookahead=getattr(args, "lookahead", 0.7))
    modes = (
        ["expert", "blind", "noisy", "detour"] if args.mode == "mixed" else [args.mode]
    )
    per_mode = max(1, args.episodes // len(modes))
    rng = np.random.default_rng(args.seed)

    all_rows: list[dict] = []
    all_eps: list[EpisodeRecord] = []
    ep_id = 0
    for mode in modes:
        # The BLIND planner is denied the forbidden geometry; everything else sees it.
        planner = MazePlanner(maze, boxes=None if mode == "blind" else boxes, cfg=pcfg)
        if mode == "detour":
            if not boxes.size:
                print("  detour: no forbidden regions in this config, skipping")
                continue
            policy = DetourPolicy(
                MazePlanner(maze, boxes=boxes, cfg=pcfg),
                MazePlanner(maze, boxes=None, cfg=pcfg),
                ccfg, boxes, rng,
            )
        else:
            policy = PlannerPolicy(planner, ccfg)
        noise = args.noise if mode == "noisy" else 0.0
        for i in range(per_mode):
            rows, rec = rollout(
                env, maze, policy, boxes, walls,
                seed=args.seed + ep_id, ep_id=ep_id, noise=noise, rng=rng,
            )
            all_rows.extend(rows)
            all_eps.append(rec)
            ep_id += 1
            if args.verbose and ep_id % 100 == 0:
                print(f"  {mode}: {ep_id} episodes, {len(all_rows)} transitions")

    meta = DatasetMetadata(
        env_id=env_id,
        generator=f"planner:{args.mode}",
        git_commit=git_commit(),
        created=time.strftime("%Y-%m-%dT%H:%M:%S"),
        seeds=[args.seed, args.seed + ep_id - 1],
        # The layout travels here on the ppo_sr mazes, so recording it is what lets
        # bc/train.py write a checkpoint that rebuilds the SAME maze at eval time.
        env_kwargs=dict(env_kwargs),
        constraint=asdict(cc),
        lidar=asdict(lidar),
        planner=asdict(pcfg),
        controller=asdict(ccfg),
        notes=args.notes,
    )
    env.close()
    return DemoDataset.from_transitions(all_rows, all_eps, meta)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--env-id", default=None)
    p.add_argument("--config", default=None, help="training YAML supplying the constraint block")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument(
        "--mode", default="expert",
        choices=["expert", "blind", "noisy", "detour", "mixed"],
    )
    p.add_argument("--noise", type=float, default=0.35, help="action noise sigma for --mode noisy")
    p.add_argument("--speed", type=float, default=10.0)
    p.add_argument("--clearance-weight", type=float, default=4.0)
    p.add_argument("--lookahead", type=float, default=0.7,
                   help="pure-pursuit aim distance. Lowering it stops the controller "
                        "cutting corners through one-cell passages, which is what makes "
                        "the ppo_sr MEDIUM pillar map collide at the default 0.7.")
    p.add_argument("--maze-name", default=None,
                   help="a name from ppo_sr.test_mazes.MAZES, overriding the config's "
                        "maze_map. Lets one Track B config cover the whole bank.")
    p.add_argument("--prefer-clearance", type=float, default=0.35,
                   help="clearance the planner pays no penalty for; shortfall below it "
                        "is charged at --clearance-weight")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--notes", default="")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    ds = generate(args)
    tag = (args.maze_name or args.env_id or Path(args.config).stem).replace("/", "_")
    out = Path(args.out or f"data/demos__{tag}__{args.mode}__s{args.seed}__{int(time.time())}.npz")
    # Never overwrite (section 23).
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite an experiment artifact")
    ds.save(out)
    print(json.dumps(ds.stats(), indent=2))
    print(f"\nwrote {out}  ({len(ds)} transitions, {len(ds.episodes)} episodes)")


if __name__ == "__main__":
    main()
