"""Watch a trained policy. GIVEN.

Three output modes, deliberately in increasing order of dependency weight, so a
codec failure at 11pm on Tuesday cannot cost you the deliverable:

    # 1. zero dependencies -- the fastest way to see WHY a policy is bad
    python scripts/record.py --checkpoint runs/<run>/model.pt --mode ascii --episodes 2

    # 2. matplotlib only -- a PNG you can paste straight into the writeup
    python scripts/record.py --checkpoint runs/<run>/model.pt --mode contact-sheet

    # 3. mp4 (needs moviepy + imageio-ffmpeg, both installed)
    python scripts/record.py --checkpoint runs/<run>/model.pt --mode video --episodes 3

Use --deterministic for anything you show someone: a sampled policy looks drunk
on video even when it is good.
"""

from __future__ import annotations

import glob
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import gymnasium as gym
import numpy as np
import tyro

import envs  # noqa: F401  -- registers GridNav-v0
from envs.grid_nav import ACTION_NAMES, GridNavConfig


@dataclass
class RecordArgs:
    checkpoint: str | None = None
    """path to model.pt; omit to record a random policy"""
    env_id: str = "GridNav-v0"
    env: GridNavConfig = field(default_factory=GridNavConfig)
    mode: Literal["video", "contact-sheet", "ascii"] = "video"
    episodes: int = 3
    seed: int = 0
    deterministic: bool = True
    out: str = "videos/rollout"
    cell_px: int = 32
    """bump to 64 for anything embedded in a report"""
    max_frames: int = 24
    """contact-sheet only"""


def build_policy(args: RecordArgs, env: gym.Env):
    if not args.checkpoint:
        env.action_space.seed(args.seed)
        return lambda obs: env.action_space.sample()

    import torch

    from ppo.core import ActorCritic

    matches = sorted(glob.glob(args.checkpoint))
    if not matches:
        raise SystemExit(f"no checkpoint matches {args.checkpoint!r}")
    ckpt = torch.load(matches[-1], map_location="cpu", weights_only=False)
    agent = ActorCritic(
        int(np.prod(env.observation_space.shape)), int(env.action_space.n)
    )
    agent.load_state_dict(ckpt["state_dict"])
    agent.eval()
    return lambda obs: int(agent.act(obs, deterministic=args.deterministic))


def make_env(args: RecordArgs, render_mode: str) -> gym.Env:
    cfg = asdict(args.env) | {"cell_px": args.cell_px}
    kwargs = cfg if args.env_id.startswith("GridNav") else {}
    return gym.make(args.env_id, render_mode=render_mode, **kwargs)


def run_ascii(args: RecordArgs) -> None:
    env = make_env(args, "ansi")
    policy = build_policy(args, env)
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        total, step, done = 0.0, 0, False
        print(f"\n=== episode {ep} ===\n{env.render()}")
        while not done:
            action = policy(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            step += 1
            done = terminated or truncated
            print(
                f"\nt={step:>2}  a={ACTION_NAMES[action]:<5} r={reward:+.2f} "
                f"return={total:+.2f}\n{env.render()}"
            )
        print(
            f"--> {'GOAL' if info.get('is_success') else 'timeout'} "
            f"in {step} steps, return {total:+.3f}"
        )
    env.close()


def run_contact_sheet(args: RecordArgs) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    env = make_env(args, "rgb_array")
    policy = build_policy(args, env)
    frames = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        frames.append((env.render(), f"ep{ep} t=0", 0.0))
        total, step, done = 0.0, 0, False
        while not done and len(frames) < args.max_frames:
            action = policy(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            step += 1
            done = terminated or truncated
            frames.append((env.render(), f"ep{ep} t={step} {ACTION_NAMES[action]}", total))
        if len(frames) >= args.max_frames:
            break
    env.close()

    cols = min(6, len(frames))
    rows = int(np.ceil(len(frames) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.0 * cols, 2.2 * rows))
    for ax, (img, caption, ret) in zip(np.atleast_1d(axes).ravel(), frames):
        ax.imshow(img)
        ax.set_title(f"{caption}\nG={ret:+.2f}", fontsize=7)
        ax.axis("off")
    for ax in np.atleast_1d(axes).ravel()[len(frames) :]:
        ax.axis("off")
    fig.tight_layout()

    out = Path(args.out).with_suffix(".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def run_video(args: RecordArgs) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = make_env(args, "rgb_array")
    # RecordVideo reads metadata["render_fps"] (6 for GridNav -- 30 would make a
    # 20-step episode a 0.6s blur).
    env = gym.wrappers.RecordVideo(
        env,
        video_folder=str(out),
        episode_trigger=lambda i: i < args.episodes,
        name_prefix="rollout",
        disable_logger=True,
    )
    policy = build_policy(args, env)
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done = False
        while not done:
            obs, _, terminated, truncated, _ = env.step(policy(obs))
            done = terminated or truncated
    env.close()
    written = sorted(out.glob("*.mp4"))
    print(f"wrote {len(written)} clip(s) to {out}: {[p.name for p in written]}")


def main(args: RecordArgs) -> None:
    {"ascii": run_ascii, "contact-sheet": run_contact_sheet, "video": run_video}[args.mode](args)


if __name__ == "__main__":
    main(tyro.cli(RecordArgs))
