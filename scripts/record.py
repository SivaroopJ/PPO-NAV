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
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import gymnasium as gym
import numpy as np
import tyro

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
from envs.grid_nav import ACTION_NAMES, GridNavConfig
from ppo.config import coerce_env_kwargs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval import _ObsNormalizer, _checkpoint_obs_rms  # noqa: E402  -- sibling, not a package


@dataclass
class RecordArgs:
    checkpoint: str | None = None
    """path to model.pt; omit to record a random policy"""
    env_id: str = "GridNav-v0"
    env: GridNavConfig = field(default_factory=GridNavConfig)
    env_kwargs: dict = field(default_factory=dict)
    """gym.make kwargs for non-GridNav envs. Read from the checkpoint when one
    is given, so a PointMaze policy is recorded on the setting it trained on."""
    mode: Literal["video", "contact-sheet", "ascii"] = "video"
    episodes: int = 3
    seed: int = 0
    deterministic: bool = True
    out: str = "videos/rollout"
    cell_px: int = 32
    """bump to 64 for anything embedded in a report"""
    max_frames: int = 24
    """contact-sheet only"""
    stride: int = 1
    """contact-sheet only: keep every Nth frame. Use ~8 on PointMaze, whose
    episodes run to 300 steps."""


def _describe(action) -> str:
    """Caption for one action. Discrete gets a name, continuous gets numbers."""
    arr = np.asarray(action)
    if arr.ndim == 0:
        return ACTION_NAMES[int(arr)]
    return "[" + ",".join(f"{v:+.2f}" for v in arr.ravel()) + "]"


def build_policy(args: RecordArgs, env: gym.Env):
    """Returns (policy_fn, obs_transform). obs_transform is identity unless the
    checkpoint was trained with normalize_obs, in which case the SAME frozen
    statistics must be replayed or the policy is being shown inputs it never
    saw -- which looks like a bad policy on video rather than a bug."""
    identity = lambda o: o  # noqa: E731
    continuous = isinstance(env.action_space, gym.spaces.Box)

    if not args.checkpoint:
        env.action_space.seed(args.seed)
        return (lambda obs: env.action_space.sample()), identity

    import torch

    from ppo.core import ActorCritic

    matches = sorted(glob.glob(args.checkpoint))
    if not matches:
        raise SystemExit(f"no checkpoint matches {args.checkpoint!r}")
    ckpt = torch.load(matches[-1], map_location="cpu", weights_only=False)

    n_actions = int(env.action_space.shape[0]) if continuous else int(env.action_space.n)
    agent = ActorCritic(
        int(np.prod(env.observation_space.shape)), n_actions, continuous=continuous
    )
    agent.load_state_dict(ckpt["state_dict"])
    agent.eval()

    transform = identity
    rms = _checkpoint_obs_rms(ckpt)
    if rms is not None:
        transform = _ObsNormalizer(rms)

    if continuous:
        low, high = env.action_space.low, env.action_space.high
        policy = lambda obs: np.clip(  # noqa: E731
            agent.act(obs, deterministic=args.deterministic), low, high
        )
    else:
        policy = lambda obs: int(agent.act(obs, deterministic=args.deterministic))  # noqa: E731
    return policy, transform


def checkpoint_env_settings(args: RecordArgs) -> RecordArgs:
    """Record the policy on what it TRAINED on, not on the CLI defaults."""
    if not args.checkpoint:
        return args
    import torch

    matches = sorted(glob.glob(args.checkpoint))
    if not matches:
        raise SystemExit(f"no checkpoint matches {args.checkpoint!r}")
    saved = torch.load(matches[-1], map_location="cpu", weights_only=False)["args"]
    args.env_id = saved.get("env_id", args.env_id)
    if not args.env_kwargs:
        args.env_kwargs = saved.get("env_kwargs", {}) or {}
    # The GridNav env block has to be restored too, or the observation is built
    # from RecordArgs' defaults: a size-8 constrained policy would be handed a
    # 5x5 two-plane observation and the state_dict load fails with a shape
    # mismatch. `eval.py` has always restored this; `record.py` did not, which
    # only surfaced once a config changed the PLANE COUNT rather than just the
    # size. Anything the user typed on the CLI still wins.
    if args.env_id.startswith("GridNav"):
        typed = _explicit_env_overrides()
        stored = dict(saved.get("env", {}) or {})
        for key, value in (stored | typed).items():
            if hasattr(args.env, key):
                setattr(args.env, key, value)
        args.env.__post_init__()  # re-coerce the nested constraint dict
    return args


def _explicit_env_overrides() -> dict:
    """Only env fields typed on the CLI override the checkpoint's stored config.

    Same rule as scripts/eval.py:247 -- see there for why.
    """
    typed: dict = {}
    for i, tok in enumerate(sys.argv):
        if tok.startswith("--env."):
            key = tok[len("--env.") :].replace("-", "_").split("=")[0]
            raw = tok.split("=", 1)[1] if "=" in tok else sys.argv[i + 1]
            for cast in (int, float):
                try:
                    typed[key] = cast(raw)
                    break
                except ValueError:
                    continue
            else:
                typed[key] = raw
    return typed


def make_env(args: RecordArgs, render_mode: str) -> gym.Env:
    if args.env_id.startswith(("PointMaze", "AntMaze")):
        # MuJoCo needs an OpenGL backend for rgb_array; there is no window on a
        # headless box. egl works here but only with the GPUs visible, so a bare
        # CUDA_VISIBLE_DEVICES="" (what the Makefile exports) breaks rendering.
        import os

        os.environ.setdefault("MUJOCO_GL", "egl")
        if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
            del os.environ["CUDA_VISIBLE_DEVICES"]
        import gymnasium_robotics

        gym.register_envs(gymnasium_robotics)

    if args.env_id.startswith("GridNav"):
        kwargs = asdict(args.env) | {"cell_px": args.cell_px}
    else:
        # See ppo.config.coerce_env_kwargs: tyro hands us "False" as a string.
        kwargs = coerce_env_kwargs(dict(args.env_kwargs))
    # Dict observations (PointMaze) must be flattened exactly as in training.
    return adapt_observations(gym.make(args.env_id, render_mode=render_mode, **kwargs))


def run_ascii(args: RecordArgs) -> None:
    env = make_env(args, "ansi")
    policy, transform = build_policy(args, env)
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        total, step, done = 0.0, 0, False
        print(f"\n=== episode {ep} ===\n{env.render()}")
        while not done:
            action = policy(transform(obs))
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            step += 1
            done = terminated or truncated
            print(
                f"\nt={step:>2}  a={_describe(action):<5} r={reward:+.2f} "
                f"return={total:+.2f}\n{env.render()}"
            )
        print(
            f"--> {'GOAL' if info.get('is_success', info.get('success')) else 'timeout'} "
            f"in {step} steps, return {total:+.3f}"
        )
    env.close()


def run_contact_sheet(args: RecordArgs) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    env = make_env(args, "rgb_array")
    policy, transform = build_policy(args, env)
    frames = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        frames.append((env.render(), f"ep{ep} t=0", 0.0))
        total, step, done = 0.0, 0, False
        # Long-horizon envs (PointMaze allows 300 steps) would fill the sheet
        # from one episode; sample every `stride`-th frame instead.
        stride = max(1, args.stride)
        while not done and len(frames) < args.max_frames:
            action = policy(transform(obs))
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            step += 1
            done = terminated or truncated
            if step % stride == 0 or done:
                frames.append((env.render(), f"ep{ep} t={step} {_describe(action)}", total))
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
    policy, transform = build_policy(args, env)
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done = False
        while not done:
            obs, _, terminated, truncated, _ = env.step(policy(transform(obs)))
            done = terminated or truncated
    env.close()
    written = sorted(out.glob("*.mp4"))
    print(f"wrote {len(written)} clip(s) to {out}: {[p.name for p in written]}")


def main(args: RecordArgs) -> None:
    args = checkpoint_env_settings(args)
    {"ascii": run_ascii, "contact-sheet": run_contact_sheet, "video": run_video}[args.mode](args)


if __name__ == "__main__":
    main(tyro.cli(RecordArgs))
