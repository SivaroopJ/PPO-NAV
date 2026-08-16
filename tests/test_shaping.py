"""The specification for potential-based reward shaping.

Shaping that changes the optimal policy is a silent correctness bug: nothing
crashes, no test fails, and the training curve looks BETTER because the agent is
collecting a reward the task never offered. It is invisible without a targeted
test, and this is that test.

The method is the definition rather than a proxy for it. Both MDPs -- shaped and
unshaped -- are enumerated by driving the real `GridNavEnv`, value-iterated to
convergence, and compared two ways:

* Ng, Harada & Russell (1999) prove Q_shaped(s, a) == Q(s, a) - Phi(s) exactly.
  That identity is tie-free, so it is the strong assertion.
* The greedy policies must therefore agree at EVERY state, which is the property
  anyone reading a training curve actually relies on. Ties are compared as sets,
  because two implementations may break a tie differently without disagreeing.

Three potentials are covered:

* `manhattan`   -- the original.
* `bfs`         -- shortest path over `walls | permanent_blockers()`
                   (Grzes & Kudenko 2008, plan-based shaping).
* `bfs_dynamic` -- a TIME-INDEXED Phi(s, t) over `active_mask()`. Devlin &
                   Kudenko (2012) extend the invariance result to
                   F = gamma*Phi(s', t') - Phi(s, t); the `periodic` MDP below
                   is where a time-blind potential would be caught, because its
                   passable set changes within an episode.
"""

import numpy as np
import pytest

import envs  # noqa: F401
from envs.constraints import ConstraintConfig
from envs.grid_nav import MOVES, GridNavConfig, GridNavEnv

GAMMA = 0.9  # well inside (0, 1); the identity does not depend on the value

# A 5x5 grid with a wall column and a single gap, so the BFS distance and the
# Manhattan distance genuinely disagree -- otherwise `bfs` would be untested.
SIZE = 5
WALLS = [(0, 2), (1, 2), (2, 2), (3, 2)]  # gap at (4, 2)
GOAL = (0, 4)
FREE = [(r, c) for r in range(SIZE) for c in range(SIZE) if (r, c) not in WALLS]


def _base_cfg(**kw) -> dict:
    return dict(
        size=SIZE,
        max_steps=10_000,  # value iteration is on the infinite-horizon MDP
        n_walls=len(WALLS),
        random_start=False,
        random_goal=False,
        **kw,
    )


def _place(env, cell, regions=None, t=1):
    """Put the env in an exact (agent, constraint-phase) state.

    `t` is the engine's step index, i.e. the step the next `env.step()` executes.
    reset() leaves the engine at 1 and `_t` at 0; both are wound to `t` here so
    that Phi(s) is read at t and Phi(s') at t + 1, which is what the shaping
    block in `step()` does.
    """
    env.reset(seed=0, options={"agent": cell, "goal": GOAL, "walls": WALLS})
    if regions is not None:
        env._constraints._regions = [regions]
        env._constraints._fired = False
    env._agent = np.array(cell, dtype=np.int64)
    env._pos_history.reset(env._agent)
    env._t = t - 1
    if env._constraints is not None:
        env._constraints.advance_to(t)
    env._dist_cache.clear()


def _potential_at(env, cell, regions=None, t=1) -> float:
    _place(env, cell, regions, t)
    return env._potential()


def _transitions(env, states, regions=None, phases=1):
    """(state, action) -> (reward, next_state, terminated), read off the real env.

    A state is `(cell, phase)`; with `phases == 1` the phase is always 0 and the
    MDP is the ordinary stationary one.
    """
    table = {}
    for cell, phase in states:
        for a in range(len(MOVES)):
            _place(env, cell, regions, t=phase + 1)
            _, reward, terminated, truncated, _ = env.step(a)
            assert not truncated, "max_steps must be large enough not to interfere"
            nxt = (tuple(int(x) for x in env._agent), (phase + 1) % phases)
            table[(cell, phase), a] = (float(reward), nxt, bool(terminated))
    return table


def _value_iterate(table, states, gamma=GAMMA, iters=2000):
    values = {s: 0.0 for s in states}
    for _ in range(iters):
        delta = 0.0
        for s in states:
            best = max(
                r + (0.0 if term else gamma * values[nxt])
                for r, nxt, term in (table[s, a] for a in range(len(MOVES)))
            )
            delta = max(delta, abs(best - values[s]))
            values[s] = best
        if delta < 1e-12:
            break
    else:  # pragma: no cover - only if the MDP fails to contract
        pytest.fail("value iteration did not converge")
    return values


def _q_values(table, values, states, gamma=GAMMA):
    return {
        (s, a): table[s, a][0]
        + (0.0 if table[s, a][2] else gamma * values[table[s, a][1]])
        for s in states
        for a in range(len(MOVES))
    }


def _greedy_sets(q, states, tol=1e-9):
    """The set of optimal actions per state -- ties included, deliberately."""
    out = {}
    for s in states:
        best = max(q[s, a] for a in range(len(MOVES)))
        out[s] = frozenset(a for a in range(len(MOVES)) if q[s, a] > best - tol)
    return out


# ---------------------------------------------------------------------------
# 1. static MDP: manhattan and bfs


@pytest.mark.parametrize("potential", ["manhattan", "bfs"])
def test_shaping_does_not_change_the_optimal_policy(potential):
    states = [(cell, 0) for cell in FREE if cell != GOAL]
    plain = GridNavEnv(cfg=GridNavConfig(**_base_cfg(shaping=False)))
    shaped = GridNavEnv(
        cfg=GridNavConfig(
            **_base_cfg(shaping=True, shaping_gamma=GAMMA, shaping_potential=potential)
        )
    )

    t_plain = _transitions(plain, states)
    t_shaped = _transitions(shaped, states)
    q_plain = _q_values(t_plain, _value_iterate(t_plain, states), states)
    q_shaped = _q_values(t_shaped, _value_iterate(t_shaped, states), states)

    # Ng et al. (1999): shaping shifts every Q-value at a state by the SAME
    # constant -Phi(s), which is why the argmax cannot move.
    for cell, phase in states:
        phi = _potential_at(shaped, cell)
        for a in range(len(MOVES)):
            assert q_shaped[((cell, phase), a)] == pytest.approx(
                q_plain[((cell, phase), a)] - phi, abs=1e-6
            ), f"Q shifted by something other than Phi at {cell}, action {a}"

    assert _greedy_sets(q_shaped, states) == _greedy_sets(q_plain, states)


def test_the_bfs_potential_is_actually_different_from_manhattan():
    """Guard against a vacuous test above: if the two potentials agreed
    everywhere, the `bfs` parametrisation would be testing `manhattan` twice."""
    man = GridNavEnv(
        cfg=GridNavConfig(**_base_cfg(shaping=True, shaping_potential="manhattan"))
    )
    bfs = GridNavEnv(cfg=GridNavConfig(**_base_cfg(shaping=True, shaping_potential="bfs")))
    differ = [c for c in FREE if _potential_at(man, c) != _potential_at(bfs, c)]
    assert differ, "the wall layout does not separate the two potentials"
    # And the BFS one is never optimistic: a legal path is at least as long.
    for cell in FREE:
        assert _potential_at(bfs, cell) <= _potential_at(man, cell)


def test_phi_is_zero_at_the_terminal_state():
    """The guard the whole result rests on. Without Phi(terminal) := 0 the
    identity above fails and the optimal policy genuinely changes."""
    env = GridNavEnv(
        cfg=GridNavConfig(**_base_cfg(shaping=True, shaping_gamma=GAMMA, shaping_potential="bfs"))
    )
    plain = GridNavEnv(cfg=GridNavConfig(**_base_cfg(shaping=False)))
    _place(env, (0, 3))
    _, shaped_r, terminated, _, _ = env.step(3)  # right, onto the goal at (0,4)
    _place(plain, (0, 3))
    _, plain_r, _, _, _ = plain.step(3)
    assert terminated
    # gamma * 0 - Phi(s) = +1, since (0,3) is one legal step from the goal.
    assert shaped_r - plain_r == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 2. time-indexed MDP: bfs_dynamic under a periodic constraint


PERIOD, DUTY = 3, 1
# A single forbidden cell in the wall gap: while the constraint is active the
# only route between the two halves of the grid is shut, so the passable set --
# and therefore the correct potential -- changes WITHIN an episode.
REGION = np.zeros((SIZE, SIZE), dtype=bool)
REGION[4, 2] = True


def _periodic_cfg(**kw) -> dict:
    return _base_cfg(
        constraint=ConstraintConfig(
            kind="periodic", n_regions=1, period=PERIOD, duty=DUTY, violation="backtrack"
        ),
        **kw,
    )


@pytest.mark.parametrize("potential", ["manhattan", "bfs", "bfs_dynamic"])
def test_time_indexed_shaping_does_not_change_the_optimal_policy(potential):
    """Devlin & Kudenko (2012). The MDP state here is (cell, phase), so a
    potential that depends on the phase is still a function of the state --
    which is exactly why the invariance survives."""
    states = [(cell, ph) for cell in FREE if cell != GOAL for ph in range(PERIOD)]
    plain = GridNavEnv(cfg=GridNavConfig(**_periodic_cfg(shaping=False)))
    shaped = GridNavEnv(
        cfg=GridNavConfig(
            **_periodic_cfg(shaping=True, shaping_gamma=GAMMA, shaping_potential=potential)
        )
    )

    t_plain = _transitions(plain, states, regions=REGION, phases=PERIOD)
    t_shaped = _transitions(shaped, states, regions=REGION, phases=PERIOD)
    q_plain = _q_values(t_plain, _value_iterate(t_plain, states), states)
    q_shaped = _q_values(t_shaped, _value_iterate(t_shaped, states), states)

    for cell, phase in states:
        phi = _potential_at(shaped, cell, regions=REGION, t=phase + 1)
        for a in range(len(MOVES)):
            assert q_shaped[((cell, phase), a)] == pytest.approx(
                q_plain[((cell, phase), a)] - phi, abs=1e-6
            ), f"Q shifted by something other than Phi at {cell} phase {phase}"

    assert _greedy_sets(q_shaped, states) == _greedy_sets(q_plain, states)


def test_the_dynamic_potential_actually_varies_with_time():
    """Guard against vacuity again: if Phi ignored the phase, `bfs_dynamic`
    would just be `bfs` and the test above would prove nothing new."""
    env = GridNavEnv(
        cfg=GridNavConfig(**_periodic_cfg(shaping=True, shaping_potential="bfs_dynamic"))
    )
    # Indexed by the engine's step, which is what `(t % period) < duty` reads:
    # with period 3 and duty 1 the region is shut on t = 3 and open on t = 1, 2.
    by_step = {t: _potential_at(env, (4, 0), regions=REGION, t=t) for t in (1, 2, 3)}
    assert len(set(by_step.values())) > 1, by_step
    # The gap is the only route between the two halves, so while it is shut the
    # goal is unreachable and the potential takes its floor value of -size**2.
    assert by_step[3] == -float(SIZE**2)
    assert by_step[1] == by_step[2] == -8.0  # around the wall, gap open


def test_the_static_potential_ignores_time_by_design():
    """`bfs` is the worst-case potential: `permanent_blockers()` is empty for a
    `periodic` constraint, so its value is the same at every phase. That is the
    behaviour change 4 exists to fix, and pinning it keeps the two modes
    distinguishable."""
    env = GridNavEnv(cfg=GridNavConfig(**_periodic_cfg(shaping=True, shaping_potential="bfs")))
    values = {t: _potential_at(env, (4, 0), regions=REGION, t=t) for t in (1, 2, 3)}
    assert len(set(values.values())) == 1, values


# ---------------------------------------------------------------------------
# 3. plumbing


def test_config_rejects_an_unknown_potential():
    with pytest.raises(ValueError, match="shaping_potential must be one of"):
        GridNavConfig(shaping_potential="euclidean")


def test_shaping_potential_defaults_to_manhattan():
    """`configs/gridnav_shaped.yaml` predates this field and must keep its
    meaning byte for byte."""
    assert GridNavConfig().shaping_potential == "manhattan"


def test_finalize_still_requires_the_shaping_discount_to_match():
    from ppo.config import Args

    args = Args(gamma=0.99)
    args.env.shaping = True
    args.env.shaping_potential = "bfs"
    args.env.shaping_gamma = 0.95
    with pytest.raises(ValueError, match="policy-invariant"):
        args.finalize()


# ---------------------------------------------------------------------------
# 4. evaluation reports the TASK reward, not the shaped one


def test_evaluation_strips_the_shaping_term():
    """A shaped run must be comparable with an unshaped one.

    The shaping term telescopes to about -Phi(s_0) over an episode -- +5.4 on the
    8x8 constraint configs -- so evaluating with it left on reported
    `mean_return` 5.54 against an oracle of 0.95 and an "optimality" of 5.86.
    Ng et al. guarantee the shaped MDP has the same optimal policy, so the
    quantity to judge a shaped policy on is the UNSHAPED return.
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from eval import EvalArgs, _build_env

    cfg = {"size": 8, "max_steps": 48, "shaping": True, "shaping_potential": "bfs",
           "shaping_gamma": 0.99}
    env = _build_env(EvalArgs(env_id="GridNav-v0"), cfg)
    assert env.unwrapped.cfg.shaping is False
    env.close()

    # ... and an unshaped config is untouched.
    env = _build_env(EvalArgs(env_id="GridNav-v0"), {"size": 8, "max_steps": 48})
    assert env.unwrapped.cfg.shaping is False
    env.close()


def test_shaped_and_unshaped_checkpoints_are_scored_on_the_same_reward():
    """The end-to-end version: two envs built by eval.py from configs that differ
    only in `shaping` must produce identical reward streams under the same
    actions, or the two arms of the sweep are not comparable."""
    import sys
    from pathlib import Path

    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from eval import EvalArgs, _build_env

    base = {"size": 8, "max_steps": 48, "constraint": {"kind": "static", "n_regions": 3}}
    plain = _build_env(EvalArgs(env_id="GridNav-v0"), dict(base))
    shaped = _build_env(
        EvalArgs(env_id="GridNav-v0"),
        {**base, "shaping": True, "shaping_potential": "bfs", "shaping_gamma": 0.99},
    )
    rng = np.random.default_rng(0)
    for ep in range(5):
        plain.reset(seed=ep)
        shaped.reset(seed=ep)
        for _ in range(48):
            a = int(rng.integers(4))
            _, rp, tp, up, _ = plain.step(a)
            _, rs, ts, us, _ = shaped.step(a)
            assert rp == pytest.approx(rs), "shaped run scored on a different reward"
            assert (tp, up) == (ts, us)
            if tp or up:
                break
    plain.close()
    shaped.close()
