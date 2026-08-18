"""`constraint.freeze_regions` -- collapse layout entropy without touching anything else.

The flag exists to answer one question: is the static-constraint failure caused by
seeing 145,111,680 possible layouts roughly ONCE each, or by the reward geometry?
Freezing the forbidden cells cuts the layout count to `c_none`'s while leaving the
start/goal distribution -- and therefore the difficulty distribution -- alone.

The first version of this diagnostic froze the START and GOAL instead, which also
pinned the shortest path at its maximum of 14 and confounded the measurement. The
tests below pin the properties that make THIS version unconfounded.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

import envs  # noqa: F401  (registers GridNav-v0)


def _make(**constraint):
    cfg = dict(kind="static", n_regions=3, region_size=1, penalty=-1.0)
    cfg.update(constraint)
    return gym.make("GridNav-v0", size=8, max_steps=48, constraint=cfg).unwrapped


def _forbidden(env) -> np.ndarray:
    mask = np.zeros((env.cfg.size, env.cfg.size), dtype=bool)
    for region in env._constraints._regions:
        mask |= np.asarray(region, dtype=bool)
    return mask


def _survey(env, episodes=1500, seed=0):
    env.reset(seed=seed)
    starts, goals, layouts = set(), set(), set()
    for _ in range(episodes):
        env.reset()
        starts.add(tuple(env._agent))
        goals.add(tuple(env._goal))
        layouts.add(_forbidden(env).tobytes())
    return starts, goals, layouts


def test_off_by_default():
    assert _make().cfg.constraint.freeze_regions is False


def test_default_resamples_the_regions_every_episode():
    _, _, layouts = _survey(_make())
    # 1500 draws from C(61,3) = 35,990: collisions are rare, so this is ~1450+.
    assert len(layouts) > 1000


def test_frozen_gives_exactly_one_layout():
    _, _, layouts = _survey(_make(freeze_regions=True))
    assert len(layouts) == 1


def test_frozen_leaves_start_and_goal_random():
    """The whole point of Variant B: difficulty distribution must NOT change.

    Freezing start/goal instead would pin the shortest path at 14, which occurs in
    0.1% of normal episodes -- that is the confound this flag was written to avoid.
    """
    starts, goals, _ = _survey(_make(freeze_regions=True))
    assert len(starts) >= 55 and len(goals) >= 55


def test_agent_and_goal_never_land_on_a_frozen_cell():
    """Placement order is INVERTED when frozen: regions first, agent/goal around them.

    Without that inversion a frozen region could sit on the goal and the episode
    would be unwinnable through no fault of the policy.
    """
    env = _make(freeze_regions=True)
    env.reset(seed=0)
    for _ in range(1000):
        env.reset()
        mask = _forbidden(env)
        assert not mask[tuple(env._agent)]
        assert not mask[tuple(env._goal)]


def test_frozen_layout_is_independent_of_episode_seeding():
    """`scripts/eval.py` seeds every episode separately.

    If the frozen draw came from `np_random` it would be redrawn each episode and
    the evaluated task would not be the trained one. It comes from a private
    `default_rng(freeze_seed)` precisely so this holds.
    """
    env = _make(freeze_regions=True)
    seen = set()
    for s in range(50):
        env.reset(seed=s)
        seen.add(_forbidden(env).tobytes())
    assert len(seen) == 1


def test_freeze_seed_selects_a_different_layout():
    a, b = _make(freeze_regions=True, freeze_seed=0), _make(freeze_regions=True, freeze_seed=7)
    a.reset(seed=0)
    b.reset(seed=0)
    assert _forbidden(a).tobytes() != _forbidden(b).tobytes()


def test_frozen_layout_matches_across_two_envs_with_the_same_freeze_seed():
    a, b = _make(freeze_regions=True), _make(freeze_regions=True)
    a.reset(seed=1)
    b.reset(seed=99)  # different episode seed, same freeze_seed
    assert _forbidden(a).tobytes() == _forbidden(b).tobytes()


def test_frozen_regions_have_the_right_size_and_count():
    env = _make(freeze_regions=True, n_regions=3, region_size=1)
    env.reset(seed=0)
    assert _forbidden(env).sum() == 3
    env = _make(freeze_regions=True, n_regions=2, region_size=2)
    env.reset(seed=0)
    assert _forbidden(env).sum() == 8


@pytest.mark.parametrize("kind", ["static", "moving", "periodic"])
def test_flag_is_inert_for_the_stream_when_off(kind):
    """Golden invariant, narrowed to one env: with the flag off not one draw moves."""

    def stream(**extra):
        env = _make(kind=kind, **extra)
        out = []
        for s in range(3):
            obs, _ = env.reset(seed=s)
            out.append(np.asarray(obs, dtype=np.float32).copy())
            rng = np.random.default_rng(s)
            for _ in range(120):
                obs, r, term, trunc, info = env.step(int(rng.integers(4)))
                out.append(np.asarray(obs, dtype=np.float32).copy())
                out.append(np.array([r, term, trunc, info.get("cost", 0.0)], dtype=np.float64))
                if term or trunc:
                    obs, _ = env.reset()
                    out.append(np.asarray(obs, dtype=np.float32).copy())
        return np.concatenate([a.ravel() for a in out])

    np.testing.assert_array_equal(stream(), stream(freeze_regions=False))


def test_frozen_run_is_still_solvable():
    """A frozen layout must not make the task degenerate: the goal stays reachable."""
    env = _make(freeze_regions=True)
    for s in range(200):
        _, info = env.reset(seed=s)
        assert info["shortest_path"] >= 0, "goal unreachable under the frozen layout"
