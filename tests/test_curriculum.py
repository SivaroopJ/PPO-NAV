"""The specification for the success-triggered curriculum (Stage 4).

`curriculum.knob` ramps one constraint parameter from an easy `start` up to the
value the config already declares, promoting when a running success window clears
`up` and demoting when it falls to `down` (ADR; OpenAI et al. 2019).

It exists for a shape of failure that is measured rather than assumed:
`static_p025` (penalty -0.25) reaches 0.993 success on the SAME layout
distribution with the SAME full-grid observation, while `static_p5` (penalty
-5.0) reaches 0.126. A policy solving this navigation therefore exists inside
this representation class; what fails is finding it when the penalty is harsh
from step 0.

Three tests here are load-bearing:

* `test_the_checkpoint_records_the_target_not_the_start` -- the whole reason the
  config declares the hard end and the ramp climbs toward it. The other
  direction would have every curriculum run silently EVALUATED on the easy task,
  with no error and a better-looking number.
* `test_all_sub_envs_share_one_curriculum` -- the trap `share_obs_rms` exists
  for. Eight private curricula would sit at eight different difficulties at once
  and the run would be training on a task mixture nobody chose.
* `test_curriculum_off_is_byte_identical` -- off means the wrapper is never
  constructed, so `RESULTS_CONSTRAINTS.md` stays reproducible.
"""

import gymnasium as gym
import numpy as np
import pytest

import envs  # noqa: F401
from envs.grid_nav import GridNavConfig, GridNavEnv
from envs.wrappers import CurriculumState, CurriculumWrapper, build_ladder
from ppo.config import Args
from ppo.utils import make_env, make_vector_env


def _args(knob="penalty", start=-0.25, target=-5.0, **kw):
    args = Args(
        env_id="GridNav-v0",
        num_envs=kw.pop("num_envs", 4),
        num_steps=8,
        total_timesteps=kw.pop("total_timesteps", 2048),
    )
    args.env.size = 8
    args.env.max_steps = 48
    args.env.constraint.kind = "static"
    args.env.constraint.n_regions = 3
    args.env.constraint.penalty = target
    if knob:
        args.curriculum.knob = knob
        args.curriculum.start = start
        for k, v in kw.items():
            setattr(args.curriculum, k, v)
    return args.finalize()


def _find(env, cls):
    while isinstance(env, gym.Wrapper):
        if isinstance(env, cls):
            return env
        env = env.env
    return None


# ---------------------------------------------------------------------------
# 1. off by default, and off means absent


def test_curriculum_is_off_by_default():
    assert Args().curriculum.knob == ""
    assert not Args().curriculum.enabled


def test_curriculum_off_is_byte_identical():
    args = _args(knob=None)
    env = make_env(args, 0, "t")()
    assert _find(env, CurriculumWrapper) is None
    env.reset(seed=0)
    assert "curriculum_level" not in env.step(0)[4]
    env.close()


# ---------------------------------------------------------------------------
# 2. the ladder


def test_penalty_ladder_is_geometric_and_lands_exactly_on_the_target():
    ladder = build_ladder("penalty", -0.25, -5.0, 3)
    assert ladder[0] == -0.25
    assert ladder[-1] == -5.0, "the last rung IS the evaluated task"
    assert ladder[1] == pytest.approx(-(0.25 * 5.0) ** 0.5)  # geometric midpoint


def test_a_no_op_ladder_is_allowed():
    """`cu_static_p025` targets -0.25 and starts there, which makes it the
    natural control: the ramp does nothing and it must reproduce the week-2 run."""
    assert build_ladder("penalty", -0.25, -0.25, 3) == [-0.25, -0.25, -0.25]


def test_integer_ladders_are_deduplicated():
    """region_size 1 -> 2 over 3 rungs rounds to [1, 2, 2]; a rung identical to
    the one below costs a whole success window and changes nothing."""
    assert build_ladder("region_size", 1, 2, 3) == [1, 2]
    assert build_ladder("n_regions", 1, 3, 3) == [1, 2, 3]


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(knob="nonsense"), "must be one of"),
        (dict(rungs=1), "rungs must be >= 2"),
        (dict(up=0.2, down=0.5), "down < curriculum.up"),
        (dict(window=0), "window must be >= 1"),
    ],
)
def test_invalid_curriculum_config_is_rejected(kwargs, match):
    from ppo.config import CurriculumConfig

    base = dict(knob="penalty", start=-0.25)
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        CurriculumConfig(**base)


def test_finalize_revalidates_after_field_assignment():
    """__post_init__ has already run by the time a test or a script assigns a
    field, so finalize re-checks -- otherwise the error surfaces from inside
    SyncVectorEnv's constructor and the traceback names gymnasium."""
    args = Args(env_id="GridNav-v0")
    args.curriculum.knob = "penalty"
    args.curriculum.up = 0.15  # equal to the default `down`
    with pytest.raises(ValueError, match="down < curriculum.up"):
        args.finalize()


def test_curriculum_without_a_constraint_is_rejected():
    args = Args(env_id="GridNav-v0")
    args.curriculum.knob = "penalty"
    args.curriculum.start = -0.25
    with pytest.raises(ValueError, match="no constraint to ramp"):
        args.finalize()


def test_an_unplaceable_rung_fails_when_the_wrapper_is_built():
    """Mutating cfg.constraint later bypasses GridNavConfig.__post_init__, so a
    rung that cannot fit in the grid must be caught when the wrapper is built --
    not thousands of episodes in, from the region sampler.

    Reachable only for a DESCENDING ladder: ramping a geometry knob upward makes
    the declared target the hardest rung, and `gym.make` already rejects that.
    Here the start is harder than the target, which is what a mistyped
    `curriculum.start` looks like.
    """
    args = Args(env_id="GridNav-v0", num_envs=1, num_steps=8, total_timesteps=256)
    args.env.size = 4  # 16 cells; 15 regions + agent + goal does not fit
    args.env.constraint.kind = "static"
    args.env.constraint.n_regions = 3
    args.curriculum.knob = "n_regions"
    args.curriculum.start = 15
    args.finalize()
    with pytest.raises(ValueError, match="do not fit"):
        make_env(args, 0, "t")()


# ---------------------------------------------------------------------------
# 3. promotion and demotion


def _state(window=4, up=0.75, down=0.25):
    return CurriculumState([-0.25, -1.0, -5.0], window=window, up=up, down=down)


def test_promotes_after_a_window_of_successes():
    st = _state()
    for _ in range(3):
        st.record(True)
    assert st.level == 0, "must not move before the window is full"
    st.record(True)
    assert st.level == 1
    assert st.value == -1.0


def test_demotes_after_a_window_of_failures():
    st = _state()
    st.level = 2
    for _ in range(4):
        st.record(False)
    assert st.level == 1


def test_the_window_is_cleared_on_every_move():
    """Otherwise one strong window promotes, and the very next episode promotes
    again on evidence gathered at the rung below."""
    st = _state()
    for _ in range(4):
        st.record(True)
    assert st.level == 1
    st.record(True)
    assert st.level == 1, "promoted twice on one window of evidence"


def test_the_level_is_clamped_at_both_ends():
    st = _state()
    for _ in range(40):
        st.record(True)
    assert st.level == 2 and st.at_target
    for _ in range(40):
        st.record(False)
    assert st.level == 0


# ---------------------------------------------------------------------------
# 3b. the patience backstop -- the difference between a null result and a
#     broken experiment


def test_patience_promotes_a_rung_that_is_never_mastered():
    """MEASURED REASON. At penalty -1.0 the week-2 runs peak at a 200-episode
    success rate of 0.46 and never reach `up`, so a purely success-gated ramp
    stalls mid-ladder -- and the run is then EVALUATED at -5.0 having never
    trained there."""
    st = CurriculumState(
        [-0.25, -1.0, -5.0], window=1000, up=0.99, total_steps=300, patience_frac=0.25
    )
    for _ in range(74):
        st.tick()
        st.record(False)  # never succeeds; success can never promote it
    assert st.level == 0
    st.tick()
    assert st.level == 1, "patience did not fire at 25% of the budget"


def test_patience_reaches_the_target_within_the_budget():
    st = CurriculumState(
        [-0.25, -1.0, -5.0], window=1000, up=0.99, total_steps=1000, patience_frac=0.25
    )
    for _ in range(500):
        st.tick()
    assert st.at_target, "the target must be reached by halfway with 3 rungs at 0.25"


def test_patience_is_off_by_default_in_the_state():
    st = CurriculumState([-0.25, -5.0], window=2, up=0.9)
    for _ in range(10_000):
        st.tick()
    assert st.level == 0, "patience_frac defaults to 0 = no backstop"


def test_success_still_promotes_earlier_than_patience():
    """Patience is the floor, not the mechanism. A quick learner must move up
    long before the step budget for its rung runs out."""
    st = CurriculumState(
        [-0.25, -1.0], window=4, up=0.75, total_steps=10_000, patience_frac=0.5
    )
    for _ in range(4):
        st.tick()
        st.record(True)
    assert st.level == 1
    assert st.steps == 4, "promoted on success after 4 steps, not 5000"


def test_a_move_resets_the_rung_step_counter():
    st = CurriculumState(
        [-0.25, -1.0, -5.0], window=2, up=0.9, total_steps=100, patience_frac=0.25
    )
    for _ in range(2):
        st.tick()
        st.record(True)
    assert st.level == 1
    for _ in range(24):
        st.tick()
    assert st.level == 1, "the new rung must get its own full patience budget"
    st.tick()
    assert st.level == 2


def test_a_patience_schedule_that_cannot_finish_is_rejected():
    from ppo.config import CurriculumConfig

    with pytest.raises(ValueError, match="never be reached"):
        CurriculumConfig(knob="penalty", start=-0.25, rungs=4, patience_frac=0.5)


# ---------------------------------------------------------------------------
# 4. the wrapper mutates the live env, at reset only


def test_the_knob_reaches_the_running_env():
    """ConstraintEngine holds the SAME ConstraintConfig object the env reads, so
    one assignment must reach both."""
    env = GridNavEnv(
        cfg=GridNavConfig(
            size=8, max_steps=48, constraint={"kind": "static", "n_regions": 3}
        )
    )
    st = CurriculumState([-0.25, -5.0], window=2, up=0.9, down=0.1)
    wrapped = CurriculumWrapper(env, st, "penalty")
    wrapped.reset(seed=0)
    assert env.cfg.constraint.penalty == -0.25
    assert env._constraints.cfg.penalty == -0.25, "the engine sees a different object"
    st.level = 1
    wrapped.reset(seed=1)
    assert env.cfg.constraint.penalty == -5.0
    assert env._constraints.cfg.penalty == -5.0


def test_the_level_changes_only_at_reset():
    """Changing difficulty mid-episode changes the MDP under the agent, so the
    GAE bootstrap at the end of a rollout would describe a different task from
    the transitions that produced it."""
    env = GridNavEnv(
        cfg=GridNavConfig(
            size=8, max_steps=48, constraint={"kind": "static", "n_regions": 3}
        )
    )
    st = CurriculumState([-0.25, -5.0], window=1, up=0.9, down=0.1)
    wrapped = CurriculumWrapper(env, st, "penalty")
    wrapped.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(48):
        _, _, term, trunc, _ = wrapped.step(int(rng.integers(4)))
        # The level may advance as episodes end, but the LIVE penalty must not
        # move until the next reset.
        assert env.cfg.constraint.penalty == -0.25
        if term or trunc:
            break
    wrapped.reset()
    assert env.cfg.constraint.penalty == st.value


def test_the_wrapper_reports_the_level():
    env = GridNavEnv(
        cfg=GridNavConfig(
            size=8, max_steps=48, constraint={"kind": "static", "n_regions": 3}
        )
    )
    wrapped = CurriculumWrapper(env, _state(), "penalty")
    _, info = wrapped.reset(seed=0)
    assert info["curriculum_level"] == 0
    assert wrapped.step(0)[4]["curriculum_level"] == 0


# ---------------------------------------------------------------------------
# 5. the shared state -- the reason this touches ppo/utils.py


def test_all_sub_envs_share_one_curriculum():
    args = _args(num_envs=4)
    vec = make_vector_env(args, "t")
    wrappers = [_find(sub, CurriculumWrapper) for sub in vec.unwrapped.envs]
    assert len(wrappers) == 4 and all(w is not None for w in wrappers)
    first = wrappers[0].state
    assert all(w.state is first for w in wrappers), "sub-envs kept private curricula"
    vec.close()


def test_the_window_counts_episodes_from_every_sub_env():
    """`window: 200` must mean 200 episodes of experience, not 200 per sub-env.

    Counted against the episode ends actually observed across all four sub-envs:
    with private curricula each would see only its own quarter.
    """
    args = _args(num_envs=4, window=1000, up=0.99)  # window never fills; no promotion
    vec = make_vector_env(args, "t")
    state = _find(vec.unwrapped.envs[0], CurriculumWrapper).state
    vec.reset(seed=0)
    rng = np.random.default_rng(0)
    observed = 0
    for _ in range(400):
        _, _, term, trunc, _ = vec.step(rng.integers(0, 4, size=4))
        observed += int(np.count_nonzero(np.asarray(term) | np.asarray(trunc)))
    assert observed > 4, "no episode ended; the assertion below would be vacuous"
    assert state.episodes == observed, (
        f"shared state saw {state.episodes} of {observed} episodes -- "
        f"sub-envs are not sharing"
    )
    vec.close()


def test_the_ramp_reaches_the_target_and_the_env_follows():
    args = _args(num_envs=4, window=10, up=0.25, down=0.05)
    vec = make_vector_env(args, "t")
    state = _find(vec.unwrapped.envs[0], CurriculumWrapper).state
    assert [round(v, 3) for v in state.ladder] == [-0.25, -1.118, -5.0]
    vec.reset(seed=0)
    assert vec.unwrapped.envs[0].unwrapped.cfg.constraint.penalty == -0.25
    rng = np.random.default_rng(0)
    for _ in range(600):
        vec.step(rng.integers(0, 4, size=4))
    assert state.at_target, f"stalled at level {state.level} after {state.episodes} episodes"
    assert vec.unwrapped.envs[0].unwrapped.cfg.constraint.penalty == -5.0
    vec.close()


# ---------------------------------------------------------------------------
# 6. the anti-trap: evaluation must see the hard task


def test_the_checkpoint_records_the_target_not_the_start():
    """`make_env` passes asdict(args.env) to gym.make and save_checkpoint stores
    asdict(args), so the checkpoint records what the CONFIG declared. The ramp
    mutates the live env only. If the config declared the easy start instead,
    every curriculum run would be evaluated on the easy task -- no error, better
    number, wrong conclusion."""
    import sys
    from pathlib import Path

    args = _args(num_envs=2, window=10, up=0.25, down=0.05)
    vec = make_vector_env(args, "t")
    vec.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(400):
        vec.step(rng.integers(0, 4, size=2))
    state = _find(vec.unwrapped.envs[0], CurriculumWrapper).state
    assert state.level > 0, "test is vacuous unless the ramp actually moved"
    # The declared config -- which is what lands in the checkpoint -- is untouched.
    assert args.env.constraint.penalty == -5.0
    vec.close()

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from eval import EvalArgs, _build_env

    from dataclasses import asdict

    env = _build_env(EvalArgs(env_id="GridNav-v0"), asdict(args.env))
    assert env.unwrapped.cfg.constraint.penalty == -5.0
    assert _find(env, CurriculumWrapper) is None, "evaluation must not ramp anything"
    env.close()


# ---------------------------------------------------------------------------
# 7. end to end


def test_training_runs_with_a_curriculum():
    from ppo.train import train

    args = Args(
        env_id="GridNav-v0", exp_name="pytest_curriculum", num_envs=2, num_steps=32,
        total_timesteps=256, save_model=False,
    )
    args.env.size = 8
    args.env.max_steps = 24
    args.env.constraint.kind = "static"
    args.env.constraint.n_regions = 3
    args.env.constraint.penalty = -5.0
    args.curriculum.knob = "penalty"
    args.curriculum.start = -0.25
    args.curriculum.window = 20
    run_dir = train(args.finalize())
    assert (run_dir / "episodes.csv").exists()
    # The resolved config written beside the run must show the TARGET, so
    # runs/*/config.yaml stays a truthful record of what was evaluated.
    import yaml

    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert saved["env"]["constraint"]["penalty"] == -5.0
    assert saved["curriculum"]["knob"] == "penalty"
