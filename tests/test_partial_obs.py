"""The specification for partial observability.

`env.obs_window = w` replaces the full-grid observation with a `w x w` egocentric
crop. The agent plane is dropped -- the agent is always the crop centre, so it
carries no information -- and an `in_bounds` plane takes its place, without which
a crop cannot tell a wall from the edge of the world.

`Args.frame_stack` is the memory mitigation to compare against. An MLP has no
recurrence, so a windowed agent cannot remember where it has already looked.

Two tests here are load-bearing:

* `test_full_observation_is_unchanged` -- `obs_window=None` must be exactly the
  old behaviour, or every number in RESULTS.md moves.
* `test_final_obs_is_stacked_under_frame_stack` -- the truncation bootstrap in
  `ppo/train.py:115-147` reads `infos["final_obs"]` and feeds it straight to
  `get_value`. If stacking were applied outside the vector env, that array would
  be a single frame handed to a network expecting k, and the only symptom would
  be a quietly wrong critic. Four previous silent failures in this project were
  in exactly this area.
"""

import numpy as np
import pytest

import envs  # noqa: F401
from envs.grid_nav import GridNavConfig, GridNavEnv


def make(size=8, window=5, agent=(4, 4), goal=(0, 0), walls=None, seed=0, **kw):
    cfg = GridNavConfig(
        size=size, max_steps=100, random_start=False, random_goal=False,
        obs_window=window, **kw
    )
    env = GridNavEnv(cfg=cfg)
    options = {"agent": np.array(agent), "goal": np.array(goal)}
    if walls is not None:
        options["walls"] = walls
    env.reset(seed=seed, options=options)
    return env


def planes(env):
    """The current observation reshaped back to (C, w, w)."""
    side = env._obs_side
    return env._get_obs().reshape(len(env.plane_names), side, side)


# ---------------------------------------------------------------------------
# 1. the full observation is untouched


@pytest.mark.parametrize(
    "kwargs",
    [dict(size=5), dict(size=8, n_walls=6, n_hazards=5), dict(size=6, n_reward_tiles=3)],
    ids=["v0", "walls_hazards", "tiles"],
)
def test_full_observation_is_unchanged(kwargs):
    env = GridNavEnv(cfg=GridNavConfig(**kwargs))
    assert env.cfg.obs_window is None
    assert "agent" in env.plane_names and "in_bounds" not in env.plane_names
    n = kwargs["size"]
    assert env.observation_space.shape == (len(env.plane_names) * n * n,)


def test_full_observation_transition_stream_is_unchanged():
    a = GridNavEnv(cfg=GridNavConfig(size=8, n_walls=4))
    b = GridNavEnv(cfg=GridNavConfig(size=8, n_walls=4, obs_window=None, obs_oob_plane=True))
    a.reset(seed=0)
    b.reset(seed=0)
    rng = np.random.default_rng(1)
    for _ in range(150):
        act = int(rng.integers(4))
        oa, ra, ta, tra, _ = a.step(act)
        ob, rb, tb, trb, _ = b.step(act)
        assert np.array_equal(oa, ob) and ra == rb and ta == tb and tra == trb
        if ta or tra:
            a.reset()
            b.reset()


# ---------------------------------------------------------------------------
# 2. shape and plane layout


@pytest.mark.parametrize("window", [3, 5, 7])
def test_observation_shape_is_planes_times_window_squared(window):
    env = make(size=8, window=window)
    assert env.observation_space.shape == (len(env.plane_names) * window * window,)
    assert env._get_obs().shape == env.observation_space.shape
    assert env.observation_space.contains(env._get_obs())


def test_agent_plane_is_dropped_and_in_bounds_added():
    env = make(size=8, window=5)
    assert "agent" not in env.plane_names
    assert env.plane_names[0] == "in_bounds"
    assert "goal" in env.plane_names


def test_in_bounds_plane_can_be_switched_off():
    env = make(size=8, window=5, obs_oob_plane=False)
    assert env.plane_names == ["goal"]
    assert env.observation_space.shape == (25,)


def test_windowed_planes_keep_the_constraint_channels():
    from envs.constraints import ConstraintConfig

    env = make(size=8, window=5, constraint=ConstraintConfig(kind="periodic", n_regions=2))
    assert env.plane_names == [
        "in_bounds", "goal", "constraint_active", "constraint_latent", "constraint_clock",
    ]


@pytest.mark.parametrize(
    "window,match",
    [(4, "must be odd"), (2, "must be odd"), (1, "must be >= 3"), (17, r"the full state")],
)
def test_invalid_window_is_rejected(window, match):
    with pytest.raises(ValueError, match=match):
        GridNavConfig(size=8, obs_window=window)


# ---------------------------------------------------------------------------
# 3. the crop is centred, and off-grid reads as off-grid


@pytest.mark.parametrize("agent", [(4, 4), (0, 0), (7, 7), (0, 7), (3, 0)])
def test_in_bounds_plane_marks_exactly_the_real_cells(agent):
    env = make(size=8, window=5, agent=agent, goal=(1, 1) if agent != (1, 1) else (2, 2))
    w, k, n = 5, 2, 8
    ib = planes(env)[env._plane_idx["in_bounds"]]
    for dr in range(-k, k + 1):
        for dc in range(-k, k + 1):
            r, c = agent[0] + dr, agent[1] + dc
            inside = 0 <= r < n and 0 <= c < n
            assert bool(ib[dr + k, dc + k]) == inside, f"offset ({dr},{dc}) from {agent}"


def test_off_grid_cells_are_zero_in_every_content_plane():
    env = make(size=8, window=5, agent=(0, 0), goal=(4, 4), n_walls=0)
    p = planes(env)
    ib = p[env._plane_idx["in_bounds"]]
    for idx, name in enumerate(env.plane_names):
        if name == "in_bounds":
            continue
        assert np.all(p[idx][ib == 0] == 0.0), f"{name} is non-zero outside the grid"


@pytest.mark.parametrize(
    "direction,offset",
    [("up", (-1, 0)), ("down", (1, 0)), ("left", (0, -1)), ("right", (0, 1))],
)
def test_an_adjacent_wall_lands_at_the_right_crop_offset(direction, offset):
    """Row 0 is the TOP row and MOVES[0] is up. Every "my agent moves the wrong
    way" bug in this project traces back to disagreeing with that, so check all
    four directions explicitly."""
    agent = (4, 4)
    wall = (agent[0] + offset[0], agent[1] + offset[1])
    env = make(size=8, window=5, agent=agent, goal=(0, 0), walls=[wall], n_walls=1)
    k = 2
    walls_plane = planes(env)[env._plane_idx["walls"]]
    assert walls_plane[k + offset[0], k + offset[1]] == 1.0, f"{direction} wall missing"
    assert walls_plane.sum() == 1.0, "an extra wall appeared in the crop"


# ---------------------------------------------------------------------------
# 4. the goal is only visible inside the window -- the actual partial observability


def test_goal_is_invisible_outside_the_window():
    env = make(size=8, window=3, agent=(0, 0), goal=(7, 7))
    goal_plane = planes(env)[env._plane_idx["goal"]]
    assert goal_plane.sum() == 0.0, "a goal 14 cells away must not be visible"


def test_goal_appears_at_the_correct_offset_once_inside():
    env = make(size=8, window=5, agent=(4, 4), goal=(3, 5))
    goal_plane = planes(env)[env._plane_idx["goal"]]
    assert goal_plane.sum() == 1.0
    k = 2
    assert goal_plane[k + (3 - 4), k + (5 - 4)] == 1.0


def test_the_goal_becomes_visible_as_the_agent_approaches():
    env = make(size=8, window=3, agent=(0, 0), goal=(0, 3))
    assert planes(env)[env._plane_idx["goal"]].sum() == 0.0
    env.step(3)  # right -> (0,1); goal at (0,3) still 2 away, window reaches 1
    assert planes(env)[env._plane_idx["goal"]].sum() == 0.0
    env.step(3)  # right -> (0,2); goal now adjacent and inside the 3x3
    assert planes(env)[env._plane_idx["goal"]].sum() == 1.0


def test_visibility_rate_is_low_enough_to_be_a_real_pomdp():
    """Sanity: a w=3 window on 8x8 sees the goal a small fraction of the time.

    If this were high the "POMDP" arm would not be testing anything.
    """
    cfg = GridNavConfig(size=8, max_steps=64, obs_window=3)
    env = GridNavEnv(cfg=cfg)
    rng = np.random.default_rng(0)
    visible = total = 0
    for ep in range(200):
        env.reset(seed=ep)
        for _ in range(64):
            _, _, term, trunc, _ = env.step(int(rng.integers(4)))
            p = env._get_obs().reshape(len(env.plane_names), 3, 3)
            visible += int(p[env._plane_idx["goal"]].sum() > 0)
            total += 1
            if term or trunc:
                break
    rate = visible / total
    assert 0.02 < rate < 0.35, f"goal visible {rate:.1%} of steps -- not the intended regime"


# ---------------------------------------------------------------------------
# 5. no aliasing, and the observation still respects its Box


def test_windowed_observations_are_not_aliased():
    env = make(size=8, window=5, agent=(4, 4), goal=(0, 0))
    first = env._get_obs()
    kept = first.copy()
    env.step(1)
    assert np.array_equal(first, kept), "a previous observation was mutated in place"


def test_windowed_observations_stay_inside_the_declared_box():
    from envs.constraints import ConstraintConfig

    for window in (3, 5, 7):
        cfg = GridNavConfig(
            size=8, max_steps=64, n_walls=5, n_hazards=3, obs_window=window,
            constraint=ConstraintConfig(kind="periodic", n_regions=2),
        )
        env = GridNavEnv(cfg=cfg)
        rng = np.random.default_rng(window)
        for ep in range(10):
            env.reset(seed=ep)
            for _ in range(64):
                obs, _, term, trunc, _ = env.step(int(rng.integers(4)))
                assert env.observation_space.contains(obs)
                if term or trunc:
                    break


# ---------------------------------------------------------------------------
# 6. frame stacking


def test_frame_stack_multiplies_the_observation_dimension():
    from ppo.config import Args
    from ppo.utils import make_vector_env

    for stack in (1, 2, 4):
        args = Args(env_id="GridNav-v0", num_envs=2, num_steps=8, total_timesteps=256,
                    frame_stack=stack)
        args.env.size = 8
        args.env.obs_window = 5
        envs_v = make_vector_env(args.finalize(), "t")
        base = 2 * 5 * 5  # in_bounds + goal
        assert envs_v.single_observation_space.shape == (base * stack,)
        envs_v.close()


def test_frame_stack_puts_the_newest_frame_last():
    """Invisible and load-bearing: if the order flipped, the policy would be
    conditioning on the oldest frame and nothing would crash."""
    from ppo.config import Args
    from ppo.utils import make_env

    args = Args(env_id="GridNav-v0", frame_stack=3)
    args.env.size = 8
    args.env.obs_window = 5
    args.env.random_start = False
    args.env.random_goal = False
    env = make_env(args.finalize(), 0, "t")()
    base = 2 * 5 * 5
    env.reset(seed=0)
    obs, *_ = env.step(1)  # move down
    frames = np.asarray(obs).reshape(3, base)
    # The newest frame must equal the env's CURRENT observation, and the frame
    # before it must equal what the observation was one step ago.
    current = env.unwrapped._get_obs()
    assert np.allclose(frames[-1], current), "newest frame is not last"
    assert not np.allclose(frames[0], current), "stack did not advance at all"
    obs2, *_ = env.step(1)
    frames2 = np.asarray(obs2).reshape(3, base)
    assert np.allclose(frames2[-2], frames[-1]), "frames did not shift by exactly one"
    env.close()


def test_final_obs_is_stacked_under_frame_stack():
    """The truncation bootstrap feeds infos["final_obs"] straight to get_value.

    A single unstacked frame here would be silently wrong -- no exception, just a
    critic trained on garbage at every truncation.
    """
    from ppo.config import Args
    from ppo.utils import make_vector_env

    args = Args(env_id="GridNav-v0", num_envs=4, num_steps=8, total_timesteps=1024, frame_stack=4)
    args.env.size = 8
    args.env.max_steps = 6  # force frequent truncation
    args.env.obs_window = 5
    envs_v = make_vector_env(args.finalize(), "t")
    envs_v.reset(seed=0)
    expected = envs_v.single_observation_space.shape
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(40):
        _, _, _, _, infos = envs_v.step(rng.integers(0, 4, size=4))
        if "final_obs" in infos:
            for i in np.nonzero(infos["_final_obs"])[0]:
                assert np.asarray(infos["final_obs"][i]).shape == expected
                checked += 1
    assert checked > 0, "no truncation occurred; the assertion above was vacuous"
    envs_v.close()


def test_frame_stack_of_one_is_a_no_op():
    from ppo.config import Args
    from ppo.utils import make_env

    args = Args(env_id="GridNav-v0", frame_stack=1).finalize()
    env = make_env(args, 0, "t")()
    names = []
    inner = env
    while hasattr(inner, "env"):
        names.append(type(inner).__name__)
        inner = inner.env
    assert "FrameStackObservation" not in names
    env.close()


def test_finalize_rejects_a_non_positive_frame_stack():
    from ppo.config import Args

    with pytest.raises(ValueError, match="frame_stack must be >= 1"):
        Args(frame_stack=0).finalize()


def test_windowed_env_trains_end_to_end():
    """A short real run: the shapes have to survive rollout, GAE and the update."""
    from ppo.config import Args
    from ppo.train import train

    args = Args(
        env_id="GridNav-v0", exp_name="pytest_po", num_envs=2, num_steps=32,
        total_timesteps=256, frame_stack=2, save_model=False,
    )
    args.env.size = 8
    args.env.max_steps = 12
    args.env.obs_window = 5
    run_dir = train(args.finalize())
    assert (run_dir / "episodes.csv").exists()


def test_eval_rebuilds_the_frame_stack_from_the_checkpoint():
    """Evaluation must reconstruct the exact observation training used.

    `scripts/eval.py` builds a single non-vectorised env and so does not go
    through `make_env`; it therefore has to apply FrameStackObservation itself
    from the checkpoint's `frame_stack`. Without it every fs4 checkpoint failed
    to load with a shape mismatch -- which was the *good* failure. The bad one
    would have been an input of the same width carrying different content.
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from eval import EvalArgs, _build_env

    args = EvalArgs(env_id="GridNav-v0", frame_stack=4)
    args.env.size = 8
    args.env.obs_window = 5
    env = _build_env(args, {"size": 8, "obs_window": 5, "max_steps": 64})
    assert env.observation_space.shape == (2 * 5 * 5 * 4,)
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    env.close()

    args.frame_stack = 1
    env = _build_env(args, {"size": 8, "obs_window": 5, "max_steps": 64})
    assert env.observation_space.shape == (2 * 5 * 5,)
    env.close()
