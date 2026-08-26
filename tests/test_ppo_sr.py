"""Specification for PPO + Sibling Rivalry (`ppo_sr/`).

The tests are the specification. Ordered by how expensive the bug would be:

  1. `ppo/` is untouched, and `ppo_sr` cannot reach into it. That is PPO_SR.md
     section 3's hard constraint, and a violation invalidates every measurement.
  2. The GEODESIC really is geodesic. PPO_SR.md section 5: "Do NOT simply rename
     Euclidean distance as geodesic distance." The failure mode is silent -- the
     numbers stay finite and the curve merely looks like a mediocre baseline -- so it
     is pinned three ways, including the historical `_wall_boxes` bug that would have
     produced exactly that.
  3. The SR arithmetic and the Algorithm 1 selection rule, against the paper's equations.
  4. Sibling pairing: the same (s0, g), asserted on RAW state, and the reason it must
     NOT be asserted on observations.
  5. The plumbing that carries all of it into the unmodified PPO update.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

gym = pytest.importorskip("gymnasium")
gymnasium_robotics = pytest.importorskip("gymnasium_robotics")

from ppo.buffer import compute_gae  # noqa: E402
from ppo.core import ActorCritic  # noqa: E402
from ppo_sr import mazes  # noqa: E402
from ppo_sr.collect import (  # noqa: E402
    PairedEpisodeCollector,
    RawState,
    make_sr_vector_env,
    relabel_and_select,
)
from ppo_sr.config import SRArgs, SRConfig  # noqa: E402
from ppo_sr.core import SRActorCritic, normalize_anti_goal  # noqa: E402
from ppo_sr.rewards import (  # noqa: E402
    REWARD_MODES,
    GeodesicDistance,
    episode_reward,
    euclid,
)

ROOT = Path(__file__).resolve().parent.parent
gym.register_envs(gymnasium_robotics)

DELTA = 0.45


# ----------------------------------------------------------------------- helpers
def _env(maze: str = "hard", horizon: int | None = None):
    """A raw PointMaze on one of our maps, for geometry-only tests."""
    return gym.make(
        "PointMaze_Large-v3",
        maze_map=mazes.maze_map(maze),
        continuing_task=False,
        max_episode_steps=horizon or mazes.horizon(maze),
    )


def _args(maze: str = "hard", **over) -> SRArgs:
    kw = dict(
        env_id="PointMaze_Large-v3",
        num_envs=4,
        num_steps=32,
        total_timesteps=4096,
        num_minibatches=4,
        bootstrap_on_truncation=False,
        normalize_obs=True,
        maze=maze,
        seed=1,
        save_model=False,
        env_kwargs={
            "continuing_task": False,
            "maze_map": mazes.maze_map(maze),
            "max_episode_steps": 25,
        },
        sr=SRConfig(reward_mode="sr", use_anti_goal=True, epsilon=1.0, delta=DELTA),
    )
    sr_over = over.pop("sr", None)
    kw.update(over)
    if sr_over is not None:
        kw["sr"] = sr_over
    return SRArgs(**kw).finalize()


class _ScriptedAgent:
    """Drives straight at the goal. Used where episodes must END EARLY and at
    DIFFERENT times, which a random policy on a 200-step horizon never does."""

    def __init__(self, gain: float = 8.0):
        self.gain = gain

    def rollout_action(self, x: torch.Tensor):
        pos, goal, vel = x[:, 0:2], x[:, 2:4], x[:, 6:8]
        a = torch.clamp(self.gain * (goal - pos) - 2.0 * vel, -1.0, 1.0)
        return a, torch.zeros(x.shape[0])


# =========================================================== 1. ppo/ is untouched
def test_ppo_sr_never_imports_ppo_train():
    """`ppo_sr` reuses `ppo.buffer`, `ppo.core`, `ppo.utils` -- never the loop. Importing
    the loop would make it possible to call into, and later to 'just tweak', the update."""
    for path in sorted((ROOT / "ppo_sr").glob("*.py")):
        src = path.read_text()
        assert "from ppo.train" not in src, f"{path.name} imports ppo.train"
        assert "import ppo.train" not in src, f"{path.name} imports ppo.train"


def test_ppo_sr_never_rebinds_anything_in_ppo():
    """Monkey-patching `ppo.*` would defeat the git-diff guard entirely, because the
    diff would stay empty while the mathematics changed at runtime."""
    import re

    pat = re.compile(r"^\s*ppo\.[A-Za-z_]+\.[A-Za-z_]+\s*=[^=]", re.M)
    for path in sorted((ROOT / "ppo_sr").glob("*.py")):
        assert not pat.search(path.read_text()), f"{path.name} assigns into the ppo package"


def test_ppo_sr_uses_the_unmodified_compute_gae():
    """Asserts REUSE by identity, so a copy-paste of the GAE loop into `ppo_sr` fails
    here rather than silently drifting from `ppo/buffer.py`."""
    import ppo.buffer
    import ppo_sr.train

    assert ppo_sr.train.compute_gae is ppo.buffer.compute_gae


def test_ppo_diff_under_ppo_is_still_purely_additive():
    """The repo-wide contract, restated for this branch: `ppo_sr` must add zero removed
    lines under `ppo/`."""
    try:
        diff = subprocess.check_output(
            ["git", "diff", "-U0", "--", "ppo/"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        )
    except Exception:  # pragma: no cover - git absent
        pytest.skip("git not available")
    removed = [ln for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---")]
    assert not removed, "PPO lines were modified or removed:\n" + "\n".join(removed[:20])


def test_sr_args_is_a_superset_of_ppo_args():
    import dataclasses

    from ppo.config import Args

    assert {f.name for f in dataclasses.fields(Args)} <= {
        f.name for f in dataclasses.fields(SRArgs)
    }


# ====================================================== 2. the geodesic is geodesic
def test_wall_boxes_sees_walls_through_the_rg_markers():
    """PINS A BUG THAT WAS HIT. `_wall_boxes` did `np.asarray(maze.maze_map)`, which on a
    map containing the "r"/"g" markers yields a STRING array; `grid[r, c] == 1` was then
    False for every cell and it returned ZERO walls. The geodesic planner would have
    planned over an empty maze -- making "geodesic distance" identical to Euclidean
    distance, the one outcome PPO_SR.md section 5 forbids, with no visible symptom."""
    from envs.continuous_constraints import _wall_boxes

    env = _env("hard")
    marked = _wall_boxes(env.unwrapped.maze)
    assert marked.shape[0] > 0, "a bordered maze has walls; zero means the dtype bug is back"

    stripped = [[0 if c in ("r", "g") else c for c in row] for row in mazes.maze_map("hard")]
    env2 = gym.make("PointMaze_Large-v3", maze_map=stripped, continuing_task=False)
    assert np.array_equal(marked, _wall_boxes(env2.unwrapped.maze))
    env.close()
    env2.close()


def test_geodesic_disagrees_with_euclid_exactly_where_the_maze_says_it_should():
    """PPO_SR.md section 13.2. On HARD the decoy tip is 2.0 away in a straight line and
    ~15 away by any feasible route, because a wall runs the length of the corridor
    beneath it. On EASY, with no interior obstacle, the two must nearly agree."""
    env = _env("hard")
    maze = env.unwrapped.maze
    goal = np.asarray(maze.unique_goal_locations[0], float)
    geo = GeodesicDistance(maze, delta=DELTA, resolution=120)

    tip = np.array(mazes.HARD_DECOY_TIP)
    d_e, d_g = euclid(tip, goal), geo(tip, goal)
    assert d_e < 2.5, f"decoy tip should be Euclid-near the goal, got {d_e}"
    assert d_g > 5 * d_e, (
        f"decoy tip: geodesic {d_g:.2f} vs euclid {d_e:.2f}. A ratio near 1 means the "
        "planner is seeing no walls -- i.e. 'geodesic' is Euclidean in disguise."
    )
    env.close()

    env = _env("easy")
    maze = env.unwrapped.maze
    goal = np.asarray(maze.unique_goal_locations[0], float)
    geo = GeodesicDistance(maze, delta=DELTA, resolution=120)
    start = np.asarray(maze.unique_reset_locations[0], float)
    ratio = geo(start, goal) / euclid(start, goal)
    assert 0.9 < ratio < 1.15, f"open room should be near-Euclidean, got ratio {ratio:.3f}"
    env.close()


def test_geodesic_ranks_a_farther_point_with_a_shorter_route_correctly():
    """PPO_SR.md section 13.2's second half, and the discriminating case: a point that is
    FARTHER in a straight line but has a shorter feasible route must come out nearer."""
    env = _env("hard")
    maze = env.unwrapped.maze
    goal = np.asarray(maze.unique_goal_locations[0], float)
    geo = GeodesicDistance(maze, delta=DELTA, resolution=120)

    near_but_walled = np.array(mazes.HARD_DECOY_TIP)      # row 1, col 8
    far_but_open = np.array([-2.5, 0.0])                  # row 3, col 2 -- same corridor as g
    assert euclid(near_but_walled, goal) < euclid(far_but_open, goal), "premise"
    assert geo(near_but_walled, goal) > geo(far_but_open, goal), (
        "the wall-separated point must be geodesically FARTHER despite being "
        "Euclidean-nearer; otherwise the obstacle geometry is not entering the distance"
    )
    env.close()


def test_geodesic_is_zero_on_the_success_set_and_grows_away_from_it():
    env = _env("hard")
    maze = env.unwrapped.maze
    goal = np.asarray(maze.unique_goal_locations[0], float)
    geo = GeodesicDistance(maze, delta=DELTA, resolution=120)
    assert geo(goal, goal) == pytest.approx(0.0, abs=1e-9)
    assert geo(goal + np.array([0.3, 0.0]), goal) == pytest.approx(0.0, abs=1e-9), (
        "the field is multi-source-seeded over the whole delta-ball, so it must be 0 "
        "everywhere the environment would call a success"
    )
    assert geo(np.array([-3.5, 0.0]), goal) > 5.0
    env.close()


def test_geodesic_zero_set_is_the_environments_success_set_at_the_JITTERED_goal():
    """PINS A BUG THAT WAS HIT, and cost the geodesic baseline most of its success rate.

    The cache used to key on the goal CELL and seed the Dijkstra at the cell CENTRE, which
    is bounded and fast and wrong: the field's zero set is then the delta-ball around the
    cell centre while the environment's success set is the delta-ball around the JITTERED
    goal, and PointMaze jitters by up to 0.25 per axis. Measured on a trained easy-maze
    policy, 5 of 13 FAILED episodes ended with d_geo == 0 exactly -- the reward scoring a
    perfect finish on an episode the environment scored a failure.

    The invariant that must hold: a point OUTSIDE the environment's success ball must have
    strictly positive geodesic distance. Checked at the worst-case jitter, which is where
    cell-centre seeding failed.
    """
    env = _env("easy")
    maze = env.unwrapped.maze
    centre = np.asarray(maze.unique_goal_locations[0], float)
    geo = GeodesicDistance(maze, delta=DELTA, resolution=120)

    checked = 0
    for jx in (-0.25, 0.0, 0.25):
        for jy in (-0.25, 0.0, 0.25):
            goal = centre + np.array([jx, jy])
            assert geo(goal, goal) == pytest.approx(0.0, abs=1e-9), "the goal itself"
            # A point just outside the success radius, pushed away from the goal along
            # the open direction (-x is open on the easy map from the goal cell).
            outside = goal - np.array([DELTA + 0.30, 0.0])
            assert euclid(outside, goal) > DELTA, "premise"
            assert geo(outside, goal) > 0.0, (
                f"jitter ({jx}, {jy}): a point {euclid(outside, goal):.2f} from the goal, "
                f"outside the {DELTA} success radius, reads d_geo = 0. The field is "
                "seeded somewhere other than the true goal."
            )
            checked += 1
    assert checked == 9
    env.close()


def test_geodesic_cache_is_bounded_by_the_number_of_goal_cells():
    """The bug this prevents is unbounded memory: `MazePlanner.cost_to_go` keys on the
    goal rounded to 4dp and PointMaze jitters the goal every episode, so a naive cache
    would add a 320 kB field per episode forever.

    The bound is the jitter grid, not one field: +-0.25 per axis at quantise 0.05 is at
    most 11*11 = 121 fields per goal cell. Keying on the CELL would give 1, and that is
    the wrong fix -- see
    test_geodesic_zero_set_is_the_environments_success_set_at_the_JITTERED_goal."""
    env = _env("hard")
    maze = env.unwrapped.maze
    geo = GeodesicDistance(maze, delta=DELTA, resolution=64, quantise=0.05)
    rng = np.random.default_rng(0)
    base = np.asarray(maze.unique_goal_locations[0], float)
    for _ in range(400):
        geo(np.array([0.0, 0.0]), base + rng.uniform(-0.25, 0.25, 2))
    assert geo.n_fields <= 11 * 11 * len(maze.unique_goal_locations), (
        f"cache grew to {geo.n_fields} fields, above the jitter-grid bound"
    )
    assert geo.n_fields > 1, "400 distinct jittered goals collapsed to one field"
    env.close()


def test_goal_jitter_never_crosses_a_cell_boundary():
    """The exactness claim behind the cell-keyed cache."""
    env = _env("hard")
    maze = env.unwrapped.maze
    assert maze.maze_size_scaling == 1.0
    for cell_xy in maze.unique_goal_locations:
        base = np.asarray(cell_xy, float)
        want = tuple(int(v) for v in maze.cell_xy_to_rowcol(base))
        for dx in (-0.25, 0.0, 0.249):
            for dy in (-0.25, 0.0, 0.249):
                got = tuple(int(v) for v in maze.cell_xy_to_rowcol(base + [dx, dy]))
                assert got == want, f"jitter {dx},{dy} moved the goal cell {want} -> {got}"
    env.close()


def test_geodesic_progress_telescopes():
    """The strongest single identity on the geodesic arm: with no discounting the summed
    progress reward is exactly the total distance closed."""
    env = _env("hard")
    maze = env.unwrapped.maze
    goal = np.asarray(maze.unique_goal_locations[0], float)
    geo = GeodesicDistance(maze, delta=DELTA, resolution=120)
    rng = np.random.default_rng(3)
    pos = np.array([-3.5, 2.0]) + np.cumsum(rng.uniform(-0.3, 0.3, (25, 2)), axis=0)
    pos = np.vstack([[-3.5, 2.0], pos])
    r = episode_reward("geodesic_progress", pos, goal, geodesic=geo, delta=DELTA)
    assert r.sum() == pytest.approx(geo(pos[0], goal) - geo(pos[-1], goal), abs=1e-6)
    assert np.abs(r).max() > 0, "the walk never moved; the identity is untested"
    env.close()


# ============================================ 3. the SR arithmetic and Algorithm 1
def test_euclid_rewards_change_correctly_with_distance():
    """PPO_SR.md section 13.1."""
    g = np.array([3.0, 0.0])
    near = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    far = np.array([[0.0, 0.0], [-1.0, 0.0], [-2.0, 0.0]])
    r_near = episode_reward("euclid_dense", near, g, delta=DELTA)
    r_far = episode_reward("euclid_dense", far, g, delta=DELTA)
    assert (r_near > r_far).all(), "moving toward the goal must pay more at every step"
    assert r_near.sum() > r_far.sum()
    # exact values, not just ordering
    assert r_near == pytest.approx([-2.0, -1.0])
    assert episode_reward("euclid_terminal", near, g, delta=DELTA) == pytest.approx([0.0, -1.0])
    reached = np.array([[0.0, 0.0], [3.0, 0.0]])
    assert episode_reward("euclid_terminal", reached, g, delta=DELTA)[-1] == 1.0


def test_sr_reward_matches_paper_equation_3():
    """r'(s,g,gbar) = 1 if d<=delta else min(0, -d(s,g) + d(s,gbar))."""
    g = np.array([3.0, 0.0])
    pos = np.array([[0.0, 0.0], [2.0, 0.0]])      # d(s_T, g) == 1.0
    saw_clipped = saw_unclipped = False
    for gbar, want in [
        (np.array([2.0, 0.0]), -1.0),   # sibling coincides -> exactly the naive -d
        (np.array([2.5, 0.0]), -0.5),   # sibling nearer than the goal -> partial
        (np.array([-5.0, 0.0]), 0.0),   # sibling far -> clipped at 0
    ]:
        got = episode_reward("sr", pos, g, anti_goal=gbar, delta=DELTA)[-1]
        assert got == pytest.approx(want), f"gbar={gbar}: {got} != {want}"
        saw_clipped |= got == 0.0
        saw_unclipped |= got < 0.0
    assert saw_clipped and saw_unclipped, "only one branch of the min was exercised"


def test_sr_reduces_to_naive_shaping_when_the_siblings_coincide():
    """The identity that ties the SR arm to the euclid_terminal arm: with gbar == s_T the
    anti-goal term is zero and Eq. 3 collapses to Eq. 2. If this fails, the two arms are
    not measuring what the report says they measure."""
    g = np.array([2.0, 1.0])
    rng = np.random.default_rng(0)
    for _ in range(20):
        pos = np.vstack([[0.0, 0.0], rng.uniform(-4, 4, (4, 2))])
        naive = episode_reward("euclid_terminal", pos, g, delta=DELTA)
        sr = episode_reward("sr", pos, g, anti_goal=pos[-1], delta=DELTA)
        assert sr == pytest.approx(naive)


def test_sr_reward_is_never_positive_outside_delta_and_exactly_one_inside():
    g = np.zeros(2)
    rng = np.random.default_rng(1)
    outside = inside = 0
    for _ in range(200):
        s_t, gbar = rng.uniform(-3, 3, 2), rng.uniform(-3, 3, 2)
        r = episode_reward("sr", np.vstack([np.zeros(2), s_t]), g,
                           anti_goal=gbar, delta=DELTA)[-1]
        if euclid(s_t, g) <= DELTA:
            assert r == 1.0
            inside += 1
        else:
            assert r <= 0.0
            outside += 1
    assert inside > 0 and outside > 0, "one branch never fired; the test proved nothing"


def test_sr_requires_an_anti_goal_rather_than_defaulting_it():
    """A silently-zero anti-goal would turn SR into naive shaping plus a constant, which
    would look like a mediocre result rather than a bug."""
    with pytest.raises(ValueError, match="anti_goal"):
        episode_reward("sr", np.zeros((2, 2)), np.ones(2), delta=DELTA)
    with pytest.raises(ValueError, match="GeodesicDistance"):
        episode_reward("geodesic_progress", np.zeros((2, 2)), np.ones(2), delta=DELTA)


def _fake_episode(env_index, pair_index, terminal, goal, T=3):
    from ppo_sr.collect import Episode

    pos = np.vstack([np.zeros(2)] * T + [np.asarray(terminal, float)])
    return Episode(
        obs=torch.zeros(T, 8), actions=torch.zeros(T, 2), logprobs=torch.zeros(T),
        pos=pos, goal=np.asarray(goal, float), raw_return=0.0,
        success=euclid(terminal, goal) <= DELTA, env_index=env_index, pair_index=pair_index,
    )


def test_closer_sibling_is_the_one_with_the_smaller_terminal_distance():
    """PPO_SR.md section 13.3, both orderings so the comparison is not accidentally right."""
    g = np.array([10.0, 0.0])
    for t_a, t_b, want_closer in [
        ((9.0, 0.0), (0.0, 0.0), "a"),
        ((0.0, 0.0), (9.0, 0.0), "b"),
    ]:
        eps = [_fake_episode(0, 0, t_a, g), _fake_episode(1, 0, t_b, g)]
        _kept, stats = relabel_and_select(eps, epsilon=1e9, delta=DELTA)
        assert stats[0].closer == want_closer
        assert min(stats[0].d_a, stats[0].d_b) == pytest.approx(
            euclid(t_a if want_closer == "a" else t_b, g)
        )


def test_each_trajectory_uses_the_other_siblings_terminal_state_as_its_anti_goal():
    """PPO_SR.md section 13.4. The failure this catches is using one's OWN terminal state,
    which makes the SR reward identically equal to the naive one."""
    g = np.array([10.0, 0.0])
    t_a, t_b = (9.0, 0.0), (1.0, 2.0)
    a, b = _fake_episode(0, 0, t_a, g), _fake_episode(1, 0, t_b, g)
    relabel_and_select([a, b], epsilon=1e9, delta=DELTA)
    assert np.allclose(a.anti_goal, t_b), "tau_a's anti-goal must be m(s_T^b)"
    assert np.allclose(b.anti_goal, t_a), "tau_b's anti-goal must be m(s_T^a)"
    assert not np.allclose(a.anti_goal, a.terminal())
    assert {a.role, b.role} == {"closer", "farther"}


def test_algorithm_1_selection_rule_truth_table():
    """tau_f is ALWAYS retained; tau_c only if d(s_T^c, s_T^f) < epsilon or tau_c reached
    the goal. All four corners, including the case where tau_c is DROPPED -- without that
    contrast the rule could be 'keep everything' and still pass."""
    g = np.array([10.0, 0.0])

    def run(t_c, t_f, eps):
        a, b = _fake_episode(0, 0, t_c, g), _fake_episode(1, 0, t_f, g)
        kept, stats = relabel_and_select([a, b], epsilon=eps, delta=DELTA)
        return {e.role for e in kept}, stats[0]

    # rho large, tau_c did not reach the goal -> tau_c DROPPED
    roles, st = run((5.0, 0.0), (0.0, 0.0), eps=1.0)
    assert roles == {"farther"} and not st.kept_closer and st.rho == pytest.approx(5.0)
    # rho small -> tau_c kept
    roles, st = run((5.0, 0.0), (4.5, 0.0), eps=1.0)
    assert roles == {"closer", "farther"} and st.kept_closer
    # tau_c reached the goal despite a large rho -> kept
    roles, st = run((10.0, 0.0), (0.0, 0.0), eps=1.0)
    assert roles == {"closer", "farther"} and st.kept_closer
    # epsilon = inf -> always kept (the paper's bit-flipping setting)
    roles, _ = run((5.0, 0.0), (0.0, 0.0), eps=float("inf"))
    assert roles == {"closer", "farther"}
    # tau_f is retained in every one of those cases
    assert st.kept_farther


# ================================================ 4. sibling pairing and raw state
def test_paired_seeding_gives_byte_identical_start_and_goal_in_raw_state():
    args = _args(num_envs=4, normalize_obs=False)
    envs = make_sr_vector_env(args, "test")
    obs, infos = envs.reset(seed=[7, 7, 9, 9])
    xy = np.asarray(infos[RawState.RAW_XY]).reshape(4, 2)
    goal = np.asarray(infos[RawState.RAW_GOAL]).reshape(4, 2)
    assert np.array_equal(xy[0], xy[1]) and np.array_equal(goal[0], goal[1])
    assert np.array_equal(xy[2], xy[3]) and np.array_equal(goal[2], goal[3])
    assert not np.array_equal(xy[0], xy[2]), "different seeds must give different episodes"

    # identical actions keep them identical -> the ONLY divergence is the policy's sampling
    a = np.tile(np.array([[0.3, -0.7]], np.float32), (4, 1))
    for _ in range(5):
        envs.step(a)
    xy = np.asarray(envs.step(a)[4][RawState.RAW_XY]).reshape(4, 2)
    assert np.array_equal(xy[0], xy[1]), "dynamics must be deterministic given the seed"
    envs.close()


def test_normalize_obs_makes_paired_observations_differ_even_though_raw_state_matches():
    """PINS A SUBTLETY, so nobody 'fixes' the raw-state assertion into an observation one.

    `NormalizeObservation.observation` UPDATES the shared running statistics before
    normalising, and `SyncVectorEnv` resets sub-envs sequentially, so sibling 2i+1
    normalises against a statistic sibling 2i has just moved. Identical raw states then
    give different OBSERVATIONS. Harmless -- SR needs the same (s0, g), a raw-state
    property -- but an observation-level assertion would fire on every reset."""
    args = _args(num_envs=2, normalize_obs=True)
    envs = make_sr_vector_env(args, "test")
    obs, infos = envs.reset(seed=[5, 5])
    xy = np.asarray(infos[RawState.RAW_XY]).reshape(2, 2)
    assert np.array_equal(xy[0], xy[1]), "raw state must match"
    assert not np.array_equal(obs[0], obs[1]), (
        "if these are equal the shared obs_rms is no longer being updated per sub-env; "
        "re-check share_obs_rms before relaxing the raw-state assertion"
    )
    envs.close()


def test_collector_records_exactly_the_real_transitions():
    """Post-autoreset steps are junk and must never enter an Episode. Driven by a
    SCRIPTED agent so episodes actually end early and at different times -- a random
    policy on this horizon never terminates, and the test would prove nothing."""
    # normalize_obs OFF so the scripted controller reads raw world coordinates out of
    # the observation; under normalisation obs[0:2] is not a position and it would steer
    # nowhere, which is exactly how this test first failed.
    args = _args(num_envs=4, normalize_obs=False, env_kwargs={
        "continuing_task": False, "maze_map": mazes.maze_map("easy"), "max_episode_steps": 150,
    })
    envs = make_sr_vector_env(args, "test")
    col = PairedEpisodeCollector(envs, args, torch.device("cpu"))
    eps, stats = col.collect(_ScriptedAgent())
    envs.close()

    assert len(eps) == 4 and stats.pairs == 2
    for e in eps:
        assert e.pos.shape[0] == e.length + 1, "pos must hold s_0 .. s_T"
        assert e.obs.shape[0] == e.length == e.actions.shape[0] == e.logprobs.shape[0]
    assert stats.recorded_steps == sum(e.length for e in eps)
    assert stats.recorded_steps <= stats.env_steps
    lengths = {e.length for e in eps}
    assert min(lengths) < 150, "no episode ended early; the discard path was never exercised"
    assert stats.discarded_step_frac > 0.0, (
        "episodes ended at different times but nothing was discarded -- "
        "post-autoreset transitions are leaking into the buffer"
    )
    assert any(e.success for e in eps), "the scripted agent never reached the goal"


def test_collector_rejects_a_desynchronised_pair():
    """The pair assertion must actually fire; a silent desync would degrade SR into
    shaping against an unrelated state, with no symptom but a mediocre curve."""
    args = _args(num_envs=2)
    envs = make_sr_vector_env(args, "test")
    col = PairedEpisodeCollector(envs, args, torch.device("cpu"))
    with pytest.raises(AssertionError, match="same"):
        col._assert_pairs_match(np.array([[0.0, 0.0], [1.0, 0.0]]), np.zeros((2, 2)))
    envs.close()


# ================================================= 5. the plumbing into PPO's update
def test_gae_on_one_complete_episode_matches_a_hand_written_no_bootstrap_loop():
    """The (T, 1) construction `ppo_sr/train.py` uses, against an independently written
    reference. `last_done = 1` is what makes it 'Bootstrap Value: No'."""
    T, gamma, lam = 6, 1.0, 0.98
    rew = np.zeros(T)
    rew[-1] = -2.5
    val = np.array([0.3, 0.4, 0.2, -0.1, 0.0, 0.5])
    dones = np.zeros(T)
    dones[0] = 1.0
    adv, ret = compute_gae(
        torch.tensor(rew).float().view(T, 1), torch.tensor(val).float().view(T, 1),
        torch.tensor(dones).float().view(T, 1), torch.zeros(1), torch.ones(1), gamma, lam,
    )
    ref = np.zeros(T)
    last = 0.0
    for t in reversed(range(T)):
        nonterm = 0.0 if t == T - 1 else 1.0
        nv = 0.0 if t == T - 1 else val[t + 1]
        delta = rew[t] + gamma * nv * nonterm - val[t]
        last = delta + gamma * lam * nonterm * last
        ref[t] = last
    assert adv.numpy().ravel() == pytest.approx(ref, abs=1e-5)
    assert ret.numpy().ravel() == pytest.approx(ref + val, abs=1e-5)


def test_dones_index_zero_is_never_read_by_compute_gae():
    """`ppo_sr/train.py` sets dones[0] = 1 documentarily. This asserts it is inert, so a
    future reader does not 'fix' it into something load-bearing."""
    T = 5
    rew = torch.randn(T, 1)
    val = torch.randn(T, 1)
    out = []
    for d0 in (0.0, 1.0):
        dones = torch.zeros(T, 1)
        dones[0] = d0
        out.append(compute_gae(rew, val, dones, torch.zeros(1), torch.ones(1), 1.0, 0.98)[0])
    assert torch.equal(out[0], out[1])


def test_array_split_minibatching_is_an_exact_partition():
    """`RolloutBuffer.minibatches` cannot be used (the batch is ragged), so the exactness
    property it is tested for is re-pinned on `np.array_split` -- at a batch size that is
    NOT divisible by num_minibatches, which is the only interesting case."""
    rng = np.random.default_rng(0)
    for B, k in [(1000, 16), (997, 16), (17, 4), (4, 4)]:
        chunks = np.array_split(rng.permutation(B), k)
        flat = np.concatenate(chunks)
        assert np.array_equal(np.sort(flat), np.arange(B)), "not a partition"
        sizes = [len(c) for c in chunks]
        assert max(sizes) - min(sizes) <= 1, f"uneven minibatches {sizes}"


def test_sr_actor_critic_contains_an_unmodified_actor_critic():
    ref = ActorCritic(8, 2, continuous=True)
    agent = SRActorCritic(8, 2, continuous=True, use_anti_goal=True)
    got, want = agent.eval_compatible_state_dict(), ref.state_dict()
    assert set(got) == set(want)
    for k in want:
        assert got[k].shape == want[k].shape


def test_actor_init_is_identical_with_and_without_the_anti_goal():
    """`ppo/core.py` builds its critic BEFORE its actor, and both draw from the global
    torch RNG. If the SR arm built a wider critic first, its ACTOR would start from
    different weights than the baselines' at the same seed, and the four arms would
    differ at initialisation by something other than the reward."""
    torch.manual_seed(0)
    sr = SRActorCritic(8, 2, continuous=True, use_anti_goal=True)
    torch.manual_seed(0)
    base = SRActorCritic(8, 2, continuous=True, use_anti_goal=False)
    torch.manual_seed(0)
    vanilla = ActorCritic(8, 2, continuous=True)
    for k, v in vanilla.state_dict().items():
        assert torch.equal(sr.ac.state_dict()[k], v), f"{k} differs on the SR arm"
        assert torch.equal(base.ac.state_dict()[k], v), f"{k} differs on the baseline arm"
    assert hasattr(sr, "sr_critic") and not hasattr(base, "sr_critic"), (
        "off must mean NEVER CONSTRUCTED -- an sr_critic fed zeros is not equivalent, "
        "because the orthogonal draw on a wider matrix differs in every column"
    )


def test_the_anti_goal_actually_reaches_the_critic():
    """Anti-vacuity: if the critic ignored gbar, every SR result would be the ablation."""
    agent = SRActorCritic(8, 2, continuous=True, use_anti_goal=True)
    x = torch.randn(4, 8)
    v1 = agent.get_value(x, torch.zeros(4, 2))
    v2 = agent.get_value(x, torch.full((4, 2), 3.0))
    assert not torch.allclose(v1, v2)
    with pytest.raises(ValueError, match="anti-goal"):
        agent.get_value(x)


def test_normalize_anti_goal_uses_the_goal_slice_of_the_observation_statistics():
    """The anti-goal is a point in the same space as the goal, so it must be normalised
    with the goal's statistics -- obs[2:4] under gymnasium's sorted-key flattening."""
    rms = {"mean": np.arange(8.0), "var": np.ones(8), "count": 10.0}
    out = normalize_anti_goal([[2.0, 3.0]], rms).ravel()
    assert out == pytest.approx([0.0, 0.0], abs=1e-6)   # mean[2:4] == [2, 3]
    assert normalize_anti_goal([[2.0, 3.0]], None).ravel() == pytest.approx([2.0, 3.0])


def test_config_rejects_the_combinations_that_would_silently_change_the_experiment():
    with pytest.raises(ValueError, match="even"):
        _args(num_envs=3)
    with pytest.raises(ValueError, match="bootstrap_on_truncation"):
        _args(bootstrap_on_truncation=True)
    with pytest.raises(ValueError, match="use_anti_goal"):
        _args(sr=SRConfig(reward_mode="euclid_dense", use_anti_goal=True))
    with pytest.raises(ValueError, match="reward_mode"):
        _args(sr=SRConfig(reward_mode="nonsense", use_anti_goal=False))


def test_every_shipped_config_parses_and_covers_the_full_grid():
    from ppo_sr.config import parse_sr_args

    seen = set()
    paths = sorted((ROOT / "configs" / "ppo_sr").glob("sr_*.yaml"))
    assert len(paths) == 12, f"expected 3 mazes x 4 arms, found {len(paths)}"
    for p in paths:
        a = parse_sr_args(["--config", str(p)])
        seen.add((a.maze, a.sr.reward_mode))
        assert a.env_kwargs["max_episode_steps"] == mazes.horizon(a.maze)
        assert a.env_kwargs["maze_map"] == mazes.maze_map(a.maze)
        assert a.gamma == 1.0 and a.gae_lambda == 0.98 and a.ent_coef == 0.025
        assert a.bootstrap_on_truncation is False and a.normalize_obs is True
    arms = set(REWARD_MODES) - {"sparse"}
    assert seen == {(m, arm) for m in ("easy", "medium", "hard") for arm in arms}


def test_all_arms_share_every_ppo_hyperparameter():
    """PPO_SR.md section 7: the arms must differ ONLY in the reward mechanism."""
    import dataclasses

    from ppo.config import Args
    from ppo_sr.config import parse_sr_args

    ppo_fields = [f.name for f in dataclasses.fields(Args) if f.name not in
                  ("exp_name", "seed", "env_kwargs", "env", "curriculum", "cconstraint")]
    for maze in ("easy", "medium", "hard"):
        cfgs = {
            arm: parse_sr_args(
                ["--config", str(ROOT / "configs" / "ppo_sr" / f"sr_{maze}_{arm}.yaml")]
            )
            for arm in ("euclid_dense", "geodesic_progress", "euclid_terminal", "sr")
        }
        ref = cfgs["euclid_dense"]
        for arm, a in cfgs.items():
            for f in ppo_fields:
                assert getattr(a, f) == getattr(ref, f), (
                    f"{maze}/{arm}: PPO hyperparameter {f} differs from the other arms "
                    f"({getattr(a, f)} vs {getattr(ref, f)})"
                )


# ------------------------------------------------------------------------- slow
@pytest.mark.slow
@pytest.mark.parametrize("arm", ["euclid_dense", "geodesic_progress", "euclid_terminal", "sr"])
def test_every_arm_runs_the_unmodified_ppo_update_end_to_end(arm, tmp_path):
    """PPO_SR.md section 13.5. Also asserts the checkpoint is loadable by a PLAIN
    `ppo.core.ActorCritic`, which is what `scripts/eval.py` builds."""
    import os

    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="")
    out = subprocess.run(
        [str(ROOT / ".venv" / "bin" / "python"), "-m", "ppo_sr.train",
         "--config", str(ROOT / "configs" / "ppo_sr" / f"sr_easy_{arm}.yaml"),
         "--seed", "1", "--total_timesteps", "1600",
         # `num_steps` must shrink with the horizon, not just `max_episode_steps`.
         # The shipped configs set `num_steps = horizon`, so leaving it at 250 keeps
         # `batch_size = num_envs * num_steps = 4000` and `Args.finalize` rejects a
         # 1600-step run as "zero updates" before `train()` is ever entered. The
         # collection here is episodic, so `num_steps` only feeds that derivation.
         "--num_steps", "25",
         "--env_kwargs.max_episode_steps", "25"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=900,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    run_dir = Path(out.stdout.strip().split("-> ")[-1])
    assert (run_dir / "model.pt").exists()
    ckpt = torch.load(run_dir / "model.pt", weights_only=False)
    ActorCritic(8, 2, continuous=True).load_state_dict(ckpt["state_dict"])
    assert ckpt["critic_is_stale"] is (arm == "sr")
    assert (run_dir / "sr.csv").read_text().count("\n") > 1
    assert (run_dir / "episodes.csv").read_text().count("\n") > 1


@pytest.mark.slow
def test_ratio_is_exactly_one_before_any_gradient_step():
    """CLAUDE.md's continuous-action gate. An action dtype/shape bug leaves the loss
    finite while the ratio drifts to ~2.6 and approx_kl to ~5; 16 unit tests missed
    exactly that in `ppo_lag`."""
    import os
    import re

    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               CUDA_VISIBLE_DEVICES="", PPO_SR_DEBUG_RATIO="1")
    out = subprocess.run(
        [str(ROOT / ".venv" / "bin" / "python"), "-m", "ppo_sr.train",
         "--config", str(ROOT / "configs" / "ppo_sr" / "sr_easy_sr.yaml"),
         "--seed", "1", "--total_timesteps", "800",
         "--num_steps", "25",   # see the note in the end-to-end test above
         "--env_kwargs.max_episode_steps", "25"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=900,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    m = re.search(r"ratio mean=([\d.]+) min=([\d.]+) max=([\d.]+)", out.stdout)
    assert m, f"debug line missing:\n{out.stdout[-2000:]}"
    mean, lo, hi = (float(v) for v in m.groups())
    assert abs(mean - 1) < 1e-4 and abs(lo - 1) < 1e-3 and abs(hi - 1) < 1e-3, (mean, lo, hi)
