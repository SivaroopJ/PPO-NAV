"""The specification for reward substitution.

Context: `RESULTS_POINTMAZE.md` §4 established that PointMaze's dense reward is a
perverse objective -- `exp(-d)` every step with no step penalty means reaching
the goal FORFEITS the rest of the episode, so both our PPO and SB3 learned to
loiter. These two modes remove the incentive:

    goal_bonus  return == 1 if reached else 0     -> return IS the success rate
    step_cost   return == -(time to goal)         -> maximising return is
                                                     minimising time

The single most valuable test here is `test_goal_bonus_reproduces_the_native_
sparse_reward`: the sparse PointMaze ids already implement exactly `goal_bonus`,
so the wrapper and the environment must agree step for step. If they do not, one
of the two definitions of "reached" is wrong.
"""

import numpy as np
import pytest

import envs  # noqa: F401
from envs.wrappers import REWARD_MODES, EpisodeCostWrapper, RewardModeWrapper, goal_reached

gym = pytest.importorskip("gymnasium")
robotics = pytest.importorskip("gymnasium_robotics")

UMAZE_SPARSE = "PointMaze_UMaze-v3"
UMAZE_DENSE = "PointMaze_UMazeDense-v3"


@pytest.fixture(scope="module", autouse=True)
def _register():
    gym.register_envs(robotics)


def scripted_actions(n, seed=0):
    """A fixed action sequence -- large enough to actually reach the goal."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, size=(n, 2)).astype(np.float32)


# ---------------------------------------------------------------------------
# the sparse ids are what the plan says they are


def test_the_unsuffixed_pointmaze_id_is_the_sparse_one():
    """The registration loop suffixes DENSE, so the bare id is sparse. Getting
    this backwards would silently run the perverse objective (PLAN_POINTMAZE §1)."""
    assert gym.spec(UMAZE_SPARSE).kwargs["reward_type"] == "sparse"
    assert gym.spec(UMAZE_DENSE).kwargs["reward_type"] == "dense"


def test_sparse_reward_terminates_on_reach_when_not_continuing():
    """Termination and the +1 use the SAME 0.45 radius, which is what makes
    `goal_bonus` return exactly 1 on a successful episode."""
    env = gym.make(UMAZE_SPARSE, continuing_task=False)
    env.reset(seed=0)
    for a in scripted_actions(600, seed=1):
        _, reward, terminated, truncated, info = env.step(a)
        if terminated:
            assert reward == 1.0
            assert info["success"] is True
            break
        assert reward == 0.0
        if truncated:
            break
    env.close()


# ---------------------------------------------------------------------------
# the wrapper


def test_goal_bonus_reproduces_the_native_sparse_reward():
    """The self-check. Two independent definitions of "reached" must agree."""
    raw = gym.make(UMAZE_SPARSE, continuing_task=False)
    wrapped = RewardModeWrapper(gym.make(UMAZE_SPARSE, continuing_task=False), "goal_bonus")
    raw.reset(seed=3)
    wrapped.reset(seed=3)
    for a in scripted_actions(900, seed=5):
        _, r_raw, t_raw, tr_raw, _ = raw.step(a)
        _, r_new, t_new, tr_new, _ = wrapped.step(a)
        assert r_new == pytest.approx(r_raw), "wrapper disagrees with the native sparse reward"
        assert t_new == t_raw and tr_new == tr_raw
        if t_raw or tr_raw:
            raw.reset()
            wrapped.reset()
    raw.close()
    wrapped.close()


def test_step_cost_is_goal_bonus_minus_one():
    bonus = RewardModeWrapper(gym.make(UMAZE_SPARSE, continuing_task=False), "goal_bonus")
    cost = RewardModeWrapper(gym.make(UMAZE_SPARSE, continuing_task=False), "step_cost")
    bonus.reset(seed=2)
    cost.reset(seed=2)
    for a in scripted_actions(500, seed=7):
        _, r_bonus, term, trunc, _ = bonus.step(a)
        _, r_cost, _, _, _ = cost.step(a)
        assert r_cost == pytest.approx(r_bonus - 1.0)
        if term or trunc:
            bonus.reset()
            cost.reset()
    bonus.close()
    cost.close()


def test_step_cost_pays_exactly_minus_one_until_the_goal_then_zero():
    env = RewardModeWrapper(gym.make(UMAZE_SPARSE, continuing_task=False), "step_cost")
    env.reset(seed=4)
    reached = False
    for a in scripted_actions(900, seed=11):
        _, reward, terminated, truncated, _ = env.step(a)
        if terminated:
            assert reward == pytest.approx(0.0), "the goal step must be free"
            reached = True
            break
        assert reward == pytest.approx(-1.0), "every non-goal step costs exactly 1"
        if truncated:
            env.reset(seed=4)
    assert reached, "script never reached the goal; the assertions above were vacuous"
    env.close()


def test_goal_bonus_return_is_zero_or_one():
    """Return IS the success rate -- the property that fixes §4's perverse metric."""
    env = RewardModeWrapper(gym.make(UMAZE_SPARSE, continuing_task=False), "goal_bonus")
    for seed in range(6):
        env.reset(seed=seed)
        total = 0.0
        for a in scripted_actions(320, seed=seed):
            _, reward, terminated, truncated, _ = env.step(a)
            total += reward
            if terminated or truncated:
                break
        assert total in (0.0, 1.0), f"episodic return {total} is neither 0 nor 1"
    env.close()


def test_step_cost_return_is_minus_the_time_to_the_goal():
    env = RewardModeWrapper(gym.make(UMAZE_SPARSE, continuing_task=False), "step_cost")
    env.reset(seed=4)
    total, steps = 0.0, 0
    for a in scripted_actions(900, seed=11):
        _, reward, terminated, truncated, _ = env.step(a)
        total += reward
        steps += 1
        if terminated:
            assert total == pytest.approx(-(steps - 1)), "return must be minus time-to-goal"
            break
        if truncated:
            env.reset(seed=4)
            total, steps = 0.0, 0
    env.close()


def test_native_mode_is_a_passthrough():
    raw = gym.make(UMAZE_DENSE, continuing_task=False)
    wrapped = RewardModeWrapper(gym.make(UMAZE_DENSE, continuing_task=False), "native")
    raw.reset(seed=1)
    wrapped.reset(seed=1)
    for a in scripted_actions(200, seed=2):
        _, r_raw, t1, tr1, _ = raw.step(a)
        _, r_new, t2, tr2, _ = wrapped.step(a)
        assert r_new == pytest.approx(r_raw)
        assert (t1, tr1) == (t2, tr2)
        if t1 or tr1:
            raw.reset()
            wrapped.reset()
    raw.close()
    wrapped.close()


def test_dense_reward_is_the_perverse_one_this_replaces():
    """Documents the defect, so the fix cannot quietly regress.

    Dense pays in (0, 1] EVERY step with no step penalty, so idling accrues
    reward and finishing forfeits it. Both replacement modes make the total
    strictly non-increasing in time instead.
    """
    env = gym.make(UMAZE_DENSE, continuing_task=False)
    env.reset(seed=0)
    for a in scripted_actions(50, seed=3):
        _, reward, terminated, truncated, _ = env.step(a)
        assert 0.0 < reward <= 1.0, "dense reward is never zero and never negative"
        if terminated or truncated:
            break
    env.close()


def test_invalid_mode_is_rejected():
    with pytest.raises(ValueError, match="reward_mode must be one of"):
        RewardModeWrapper(gym.make(UMAZE_SPARSE), "sparse-ish")


def test_goal_reached_reads_both_project_conventions():
    assert goal_reached({"success": True}) is True
    assert goal_reached({"is_success": True}) is True
    assert goal_reached({"success": False, "is_success": True}) is False, "success wins"
    assert goal_reached({}) is False


def test_all_modes_are_reachable_from_the_constant():
    assert set(REWARD_MODES) == {"native", "goal_bonus", "step_cost"}


# ---------------------------------------------------------------------------
# integration: config, make_env order, and GridNav must stay untouched


def test_finalize_rejects_step_cost_with_reward_normalisation():
    """A running-std normaliser on a constant -1 reward divides by ~0."""
    from ppo.config import Args

    args = Args(reward_mode="step_cost", normalize_reward=True)
    with pytest.raises(ValueError, match="step_cost"):
        args.finalize()


def test_finalize_accepts_step_cost_without_reward_normalisation():
    from ppo.config import Args

    Args(reward_mode="step_cost", normalize_reward=False).finalize()


def test_finalize_rejects_an_unknown_reward_mode():
    from ppo.config import Args

    with pytest.raises(ValueError, match="reward_mode must be one of"):
        Args(reward_mode="nonsense").finalize()


def test_make_env_applies_the_wrapper_beneath_the_cost_wrapper():
    """Order matters: reward substitution reads the RAW info["success"]."""
    from ppo.config import Args
    from ppo.utils import make_env

    args = Args(
        env_id=UMAZE_SPARSE,
        env_kwargs={"continuing_task": False},
        reward_mode="step_cost",
        normalize_obs=False,
    ).finalize()
    env = make_env(args, 0, "test")()
    found, inner = [], env
    while hasattr(inner, "env"):
        found.append(type(inner).__name__)
        inner = inner.env
    assert "RewardModeWrapper" in found
    assert found.index("EpisodeCostWrapper") < found.index("RewardModeWrapper"), (
        "RewardModeWrapper must sit INSIDE EpisodeCostWrapper, i.e. closer to the raw env"
    )
    env.reset(seed=0)
    _, reward, _, _, _ = env.step(np.zeros(2, dtype=np.float32))
    assert reward == pytest.approx(-1.0)
    env.close()


def test_native_reward_mode_leaves_gridnav_untouched():
    """The default must not perturb any existing GridNav result."""
    from ppo.config import Args
    from ppo.utils import make_env

    args = Args(env_id="GridNav-v0", reward_mode="native").finalize()
    env = make_env(args, 0, "test")()
    names = []
    inner = env
    while hasattr(inner, "env"):
        names.append(type(inner).__name__)
        inner = inner.env
    assert "RewardModeWrapper" not in names
    env.close()


def test_gridnav_also_works_under_goal_bonus():
    """The wrapper is env-agnostic: it reads is_success on GridNav."""
    env = RewardModeWrapper(gym.make("GridNav-v0", size=5), "goal_bonus")
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    seen_goal = False
    for _ in range(400):
        _, reward, terminated, truncated, info = env.step(int(rng.integers(4)))
        assert reward in (0.0, 1.0)
        if terminated and info["is_success"]:
            assert reward == 1.0
            seen_goal = True
        if terminated or truncated:
            env.reset()
    assert seen_goal
    env.close()


def test_episode_cost_wrapper_still_functions_under_substitution():
    env = EpisodeCostWrapper(
        RewardModeWrapper(gym.make(UMAZE_SPARSE, continuing_task=False), "step_cost")
    )
    env.reset(seed=0)
    for a in scripted_actions(310, seed=0):
        _, _, terminated, truncated, info = env.step(a)
        if terminated or truncated:
            assert "episode_cost" in info
            break
    env.close()


# ---------------------------------------------------------------------------
# reward_scale -- the control for the return-scale hypothesis


def test_reward_scale_multiplies_the_substituted_reward():
    """A positive scalar cannot change the optimal policy, only the magnitude the
    critic must fit. See RESULTS_POINTMAZE_SPARSE.md section 3."""
    plain = RewardModeWrapper(gym.make(UMAZE_SPARSE, continuing_task=False), "step_cost")
    scaled = RewardModeWrapper(
        gym.make(UMAZE_SPARSE, continuing_task=False), "step_cost", scale=1 / 300
    )
    plain.reset(seed=6)
    scaled.reset(seed=6)
    for a in scripted_actions(400, seed=9):
        _, r_plain, t1, tr1, _ = plain.step(a)
        _, r_scaled, t2, tr2, _ = scaled.step(a)
        assert r_scaled == pytest.approx(r_plain / 300)
        assert (t1, tr1) == (t2, tr2)
        if t1 or tr1:
            plain.reset()
            scaled.reset()
    plain.close()
    scaled.close()


def test_reward_scale_leaves_native_mode_alone():
    raw = gym.make(UMAZE_DENSE, continuing_task=False)
    wrapped = RewardModeWrapper(gym.make(UMAZE_DENSE, continuing_task=False), "native", scale=0.01)
    raw.reset(seed=1)
    wrapped.reset(seed=1)
    for a in scripted_actions(100, seed=2):
        _, r_raw, t, tr, _ = raw.step(a)
        _, r_new, _, _, _ = wrapped.step(a)
        assert r_new == pytest.approx(r_raw), "native must stay a passthrough"
        if t or tr:
            raw.reset()
            wrapped.reset()
    raw.close()
    wrapped.close()


def test_non_positive_reward_scale_is_rejected():
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="reward_scale must be > 0"):
            RewardModeWrapper(gym.make(UMAZE_SPARSE), "step_cost", scale=bad)


def test_reward_scale_reaches_the_env_through_make_env():
    from ppo.config import Args
    from ppo.utils import make_env

    args = Args(
        env_id=UMAZE_SPARSE, env_kwargs={"continuing_task": False},
        reward_mode="step_cost", reward_scale=1 / 300, normalize_obs=False,
    ).finalize()
    env = make_env(args, 0, "test")()
    env.reset(seed=0)
    _, reward, _, _, _ = env.step(np.zeros(2, dtype=np.float32))
    assert reward == pytest.approx(-1 / 300)
    env.close()
