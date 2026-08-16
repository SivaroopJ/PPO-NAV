"""The specification for the count-based exploration bonus.

`r += beta / sqrt(N(s))`, N keyed on the agent cell, beta annealed linearly to 0
across training (Bellemare et al. 2016; Tang et al. 2017 for the gridworld
recipe). It exists for one measured failure: `ppo_c_static_p5` at 0.131 success,
where a -5.0 penalty makes standing still locally optimal and the agent avoids
the forbidden region by not moving.

The load-bearing test is `test_all_sub_envs_share_one_table`. A count table is a
running statistic in a PER-ENV wrapper, which is the exact shape of the bug
`ppo/utils.py::share_obs_rms` exists to prevent -- 8 sub-envs would keep 8
tables, each seeing an eighth of the visits, so every state would look 8x rarer
than it is and the sub-envs would disagree about which states are novel. The
reward-side version of that mistake cost Pendulum -920 against -213.

Second load-bearing test: `test_count_bonus_off_is_byte_identical`. The flag
defaults to 0.0, and at 0.0 the wrapper must not exist at all.
"""

import math

import numpy as np
import pytest

import envs  # noqa: F401
from envs.grid_nav import GridNavConfig, GridNavEnv
from envs.wrappers import CountBonusWrapper, CountTable
from ppo.config import Args
from ppo.utils import make_env, make_vector_env


def _args(**kw) -> Args:
    args = Args(
        env_id="GridNav-v0", num_envs=kw.pop("num_envs", 4), num_steps=8,
        total_timesteps=kw.pop("total_timesteps", 1024), **kw
    )
    args.env.size = 5
    return args.finalize()


def _wrapper_names(env) -> list[str]:
    names = []
    while hasattr(env, "env"):
        names.append(type(env).__name__)
        env = env.env
    return names


# ---------------------------------------------------------------------------
# 1. off by default, and off means absent


def test_count_bonus_is_off_by_default():
    assert Args().count_bonus == 0.0


def test_count_bonus_off_is_byte_identical():
    """Not merely "adds zero": the wrapper must not be constructed, so the
    transition stream and the info dict are untouched."""
    args = _args()
    env = make_env(args, 0, "t")()
    assert "CountBonusWrapper" not in _wrapper_names(env)
    env.reset(seed=0)
    info = env.step(0)[4]
    assert "count_bonus" not in info
    env.close()


@pytest.mark.parametrize("bad,match", [(-0.1, "count_bonus must be"), (0.0, None)])
def test_finalize_validates_beta(bad, match):
    args = Args(count_bonus=bad)
    if match:
        with pytest.raises(ValueError, match=match):
            args.finalize()
    else:
        args.finalize()


@pytest.mark.parametrize("frac", [0.0, -1.0, 1.5])
def test_finalize_rejects_an_impossible_anneal_fraction(frac):
    with pytest.raises(ValueError, match="count_bonus_anneal_frac"):
        Args(count_bonus=0.1, count_bonus_anneal_frac=frac).finalize()


# ---------------------------------------------------------------------------
# 2. the bonus itself


def test_bonus_is_beta_over_sqrt_n():
    table = CountTable(beta=1.0, total_steps=10**9)  # effectively no anneal
    env = CountBonusWrapper(GridNavEnv(cfg=GridNavConfig(size=5)), table)
    env.reset(seed=0, options={"agent": (0, 0), "goal": (4, 4)})
    # Bounce off the left edge repeatedly: the agent stays at (0, 0), so N of
    # that one cell goes 1, 2, 3, ... and the bonus must decay as 1/sqrt(N).
    for n in range(1, 6):
        _, reward, _, _, info = env.step(2)  # left, into the wall -- a no-op
        assert info["count_bonus"] == pytest.approx(1.0 / math.sqrt(n))
        assert reward == pytest.approx(-0.01 + 1.0 / math.sqrt(n))


def test_counts_are_global_across_episodes():
    """Novelty means "this agent has rarely been here", which is a statement
    about the whole RUN. A per-episode table would reward revisiting the same
    corner forever."""
    table = CountTable(beta=1.0, total_steps=10**9)
    env = CountBonusWrapper(GridNavEnv(cfg=GridNavConfig(size=5)), table)
    env.reset(seed=0, options={"agent": (0, 0), "goal": (4, 4)})
    first = env.step(2)[4]["count_bonus"]
    env.reset(seed=1, options={"agent": (0, 0), "goal": (4, 4)})
    second = env.step(2)[4]["count_bonus"]
    assert first == pytest.approx(1.0)
    assert second == pytest.approx(1.0 / math.sqrt(2)), "the table was reset"


def test_beta_anneals_linearly_to_zero_and_stays_there():
    """The bonus biases the objective. Only beta -> 0 makes the FINAL objective
    the true one, which is what lets the run be judged on `episodic_return`."""
    table = CountTable(beta=1.0, total_steps=100)
    assert table.current_beta() == pytest.approx(1.0)
    table.steps = 25
    assert table.current_beta() == pytest.approx(0.75)
    table.steps = 100
    assert table.current_beta() == pytest.approx(0.0)
    table.steps = 500  # past the end of training -- must not go negative
    assert table.current_beta() == 0.0


def test_anneal_frac_compresses_the_schedule():
    table = CountTable(beta=1.0, total_steps=100, anneal_frac=0.5)
    table.steps = 25
    assert table.current_beta() == pytest.approx(0.5)
    table.steps = 50
    assert table.current_beta() == pytest.approx(0.0)


def test_a_fully_annealed_bonus_reproduces_the_plain_reward():
    plain = GridNavEnv(cfg=GridNavConfig(size=5))
    table = CountTable(beta=1.0, total_steps=1)  # already over
    table.steps = 10
    bonused = CountBonusWrapper(GridNavEnv(cfg=GridNavConfig(size=5)), table)
    plain.reset(seed=3)
    bonused.reset(seed=3)
    rng = np.random.default_rng(0)
    for _ in range(40):
        a = int(rng.integers(4))
        _, rp, tp, up, _ = plain.step(a)
        _, rb, tb, ub, _ = bonused.step(a)
        assert (rp, tp, up) == (rb, tb, ub)
        if tp or up:
            break


def test_the_bonus_never_changes_the_dynamics():
    table = CountTable(beta=0.5, total_steps=10**9)
    plain = GridNavEnv(cfg=GridNavConfig(size=5, n_walls=3))
    bonused = CountBonusWrapper(GridNavEnv(cfg=GridNavConfig(size=5, n_walls=3)), table)
    rng = np.random.default_rng(1)
    for ep in range(10):
        plain.reset(seed=ep)
        bonused.reset(seed=ep)
        for _ in range(20):
            a = int(rng.integers(4))
            _, _, tp, up, _ = plain.step(a)
            _, _, tb, ub, _ = bonused.step(a)
            assert (tp, up) == (tb, ub)
            assert np.array_equal(plain._agent, bonused.unwrapped._agent)
            if tp or up:
                break


# ---------------------------------------------------------------------------
# 3. the shared table -- the whole reason this touches ppo/utils.py


def test_all_sub_envs_share_one_table():
    args = _args(num_envs=4, count_bonus=0.1)
    vec = make_vector_env(args, "t")
    wrappers = [
        w
        for sub in vec.unwrapped.envs
        for w in [_find(sub, CountBonusWrapper)]
        if w is not None
    ]
    assert len(wrappers) == 4
    first = wrappers[0].table
    assert all(w.table is first for w in wrappers), "sub-envs kept private tables"
    vec.close()


def test_visits_from_every_sub_env_land_in_the_same_table():
    """The consequence that matters: after one vector step of N envs the shared
    table has seen N visits, not 1."""
    args = _args(num_envs=4, count_bonus=0.1)
    vec = make_vector_env(args, "t")
    table = _find(vec.unwrapped.envs[0], CountBonusWrapper).table
    vec.reset(seed=0)
    assert table.steps == 0
    vec.step(np.zeros(4, dtype=np.int64))
    assert table.steps == 4, "the anneal clock is counting one sub-env, not all of them"
    assert sum(table.counts.values()) == 4
    vec.close()


def test_the_shared_clock_anneals_on_total_env_steps():
    """`total_timesteps` counts steps across ALL sub-envs, so the anneal clock
    has to as well -- otherwise beta would still be at 7/8 of its initial value
    when training ends."""
    args = _args(num_envs=4, total_timesteps=128, count_bonus=1.0)
    vec = make_vector_env(args, "t")
    table = _find(vec.unwrapped.envs[0], CountBonusWrapper).table
    vec.reset(seed=0)
    for _ in range(32):  # 32 * 4 = 128 = total_timesteps
        vec.step(np.zeros(4, dtype=np.int64))
    assert table.steps == 128
    assert table.current_beta() == pytest.approx(0.0)
    vec.close()


def test_share_count_table_is_a_no_op_when_the_bonus_is_off():
    from ppo.utils import share_count_table

    args = _args(num_envs=2)
    vec = make_vector_env(args, "t")
    share_count_table(vec)  # must not raise on a stack with no wrapper
    vec.close()


def _find(env, cls):
    import gymnasium as gym

    while isinstance(env, gym.Wrapper):
        if isinstance(env, cls):
            return env
        env = env.env
    return None


# ---------------------------------------------------------------------------
# 4. end to end


def test_training_runs_with_the_bonus_on():
    from ppo.train import train

    args = Args(
        env_id="GridNav-v0", exp_name="pytest_count", num_envs=2, num_steps=32,
        total_timesteps=256, save_model=False, count_bonus=0.05,
    )
    args.env.size = 5
    run_dir = train(args.finalize())
    assert (run_dir / "episodes.csv").exists()


def test_evaluation_never_applies_the_bonus():
    """scripts/eval.py builds its own single env and never goes through
    make_env, so every reported evaluation number is bonus-free by construction.
    Pinned because the opposite would silently inflate `mean_return`."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from eval import EvalArgs, _build_env

    args = EvalArgs(env_id="GridNav-v0")
    env = _build_env(args, {"size": 5})
    assert "CountBonusWrapper" not in _wrapper_names(env)
    env.close()
