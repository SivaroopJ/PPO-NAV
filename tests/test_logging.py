"""Pin the logging contract.

Two bugs in this project were logging bugs, not algorithm bugs, and both were
silent: a missing `charts/episodic_return` made a run that learned nothing look
identical to one that learned, and phantom zero-length episode records depressed
every training curve by ~13%. Neither crashed; neither failed a test.

These tests exist so a third one fails loudly instead.

See RESULTS_EXPLAINED.md V.2, V.3 and VII.0/VII.6.
"""

from __future__ import annotations

import csv

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.vector import AutoresetMode

from envs.grid_nav import GridNavConfig, GridNavEnv
from envs.wrappers import EpisodeCostWrapper
from ppo.config import Args
from ppo.utils import Logger, make_vector_env

NUM_ENVS = 4


def _args(**kw) -> Args:
    """A tiny, fast Args. finalize() must run: it fills batch_size etc."""
    base = dict(
        env_id="GridNav-v0",
        exp_name="test",
        num_envs=NUM_ENVS,
        num_steps=8,
        total_timesteps=NUM_ENVS * 8,
        torch_threads=1,
        save_model=False,
    )
    base.update(kw)
    env_cfg = base.pop("env", None)
    args = Args(**base)
    if env_cfg is not None:
        args.env = env_cfg
    return args.finalize()


def _rows(run_dir) -> list[dict]:
    with open(run_dir / "episodes.csv") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------- V.3 / VII.0


def test_zero_length_records_are_never_logged(tmp_path):
    """The regression guard. A phantom record must not reach TensorBoard or CSV.

    Feeding the payload directly is deliberate: it pins the FILTER, independently
    of whether this particular gymnasium version happens to emit phantoms.
    """
    logger = Logger(_args(), tmp_path / "run")
    infos = {
        "_episode": np.array([True, True, False, True]),
        "episode": {
            "r": np.array([0.9, 0.0, 0.0, -0.2], dtype=np.float32),
            "l": np.array([3, 0, 0, 20], dtype=np.int32),  # index 1 is the phantom
        },
    }
    logger.log_step_infos(infos, global_step=128)
    logger.close()

    rows = _rows(tmp_path / "run")
    assert [int(r["episodic_length"]) for r in rows] == [3, 20]
    assert logger.n_episodes == 2
    assert logger.n_phantom == 1


def test_a_batch_of_only_phantoms_logs_nothing(tmp_path):
    logger = Logger(_args(), tmp_path / "run")
    logger.log_step_infos(
        {
            "_episode": np.array([True, True]),
            "episode": {
                "r": np.zeros(2, dtype=np.float32),
                "l": np.zeros(2, dtype=np.int32),
            },
        },
        global_step=0,
    )
    logger.close()
    assert _rows(tmp_path / "run") == []
    assert logger.n_phantom == 2


def test_no_zero_length_episode_survives_a_real_rollout(tmp_path):
    """End-to-end over the real vector stack, which is where phantoms come from."""
    args = _args(env=GridNavConfig(size=5, max_steps=4))
    envs = make_vector_env(args, "test")
    logger = Logger(args, tmp_path / "run")
    envs.reset(seed=0)
    for step in range(200):
        _, _, _, _, infos = envs.step(
            np.array([envs.single_action_space.sample() for _ in range(NUM_ENVS)])
        )
        logger.log_step_infos(infos, global_step=step * NUM_ENVS)
    logger.close()
    envs.close()

    rows = _rows(tmp_path / "run")
    assert rows, "no episodes logged at all -- the V.2 failure mode"
    assert all(int(r["episodic_length"]) > 0 for r in rows)
    # Every logged return must be consistent with its length: GridNav always
    # pays step_penalty, so a real episode can never score exactly 0.0.
    assert all(float(r["episodic_return"]) != 0.0 for r in rows)


def test_gymnasium_still_emits_the_phantom_records(tmp_path):
    """Positive control, and documentation of WHY the filter exists.

    Under AutoresetMode.SAME_STEP the vector RecordEpisodeStatistics wrapper
    emits a second, zeroed record when an episode ends on the step right after
    an autoreset. If this test ever fails, upstream fixed it and the filter in
    Logger.log_step_infos becomes redundant (harmless) -- but we want to notice.
    """
    envs = gym.wrappers.vector.RecordEpisodeStatistics(
        gym.vector.SyncVectorEnv(
            [lambda: GridNavEnv(cfg=GridNavConfig(size=5, max_steps=2)) for _ in range(NUM_ENVS)],
            autoreset_mode=AutoresetMode.SAME_STEP,
        )
    )
    envs.reset(seed=0)
    seen = False
    for _ in range(100):
        _, _, _, _, infos = envs.step(np.zeros(NUM_ENVS, dtype=np.int64))
        if "episode" in infos and infos["_episode"].any():
            seen |= bool((infos["episode"]["l"][infos["_episode"]] == 0).any())
    envs.close()
    assert seen, "no phantom records produced -- upstream may have fixed this"


# -------------------------------------------------------- write batching


def _tb_tags(run_dir) -> dict[str, list]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(str(run_dir))
    acc.Reload()
    return {tag: acc.Scalars(tag) for tag in acc.Tags()["scalars"]}


def test_csv_keeps_per_episode_resolution_tensorboard_gets_the_mean(tmp_path):
    """The batching contract: full resolution in CSV, one windowed point in TB.

    plot_curves.py reads the CSV, so the deliverable figure is unaffected.
    """
    logger = Logger(_args(), tmp_path / "run")
    logger.log_step_infos(
        {
            "_episode": np.array([True, True, True]),
            "episode": {
                "r": np.array([1.0, 0.0, 0.5], dtype=np.float32),
                "l": np.array([2, 4, 6], dtype=np.int32),
            },
        },
        global_step=64,
    )
    logger.log_update(global_step=64, iteration=1, lr=1e-4, policy_loss=0.0)
    logger.close()

    rows = _rows(tmp_path / "run")
    assert [float(r["episodic_return"]) for r in rows] == [1.0, 0.0, 0.5]

    tags = _tb_tags(tmp_path / "run")
    ret = tags["charts/episodic_return"]
    assert len(ret) == 1, "one windowed point per iteration, not one per episode"
    assert ret[0].value == pytest.approx(0.5)  # mean of 1.0, 0.0, 0.5
    assert tags["charts/episodic_length"][0].value == pytest.approx(4.0)


def test_all_four_episode_charts_still_exist(tmp_path):
    """Checklist item 0: the chart you rely on must actually exist.

    Two separate incidents in this project were a MISSING series, so a change to
    the write path has to prove it did not drop one.
    """
    logger = Logger(_args(), tmp_path / "run")
    logger.log_step_infos(
        {
            "_episode": np.array([True]),
            "episode": {"r": np.array([0.9], np.float32), "l": np.array([3], np.int32)},
        },
        global_step=64,
    )
    logger.log_update(global_step=64, iteration=1, lr=1e-4)
    logger.close()

    tags = set(_tb_tags(tmp_path / "run"))
    assert {
        "charts/episodic_return",
        "charts/episodic_length",
        "charts/episodic_cost",
        "charts/is_success",
        "charts/learning_rate",
        "charts/SPS",
    } <= tags


def test_trailing_episodes_are_not_lost_at_close(tmp_path):
    """Episodes after the last log_update() must still reach TensorBoard."""
    logger = Logger(_args(), tmp_path / "run")
    logger.log_update(global_step=64, iteration=1, lr=1e-4)
    logger.log_step_infos(
        {
            "_episode": np.array([True]),
            "episode": {"r": np.array([0.7], np.float32), "l": np.array([5], np.int32)},
        },
        global_step=128,
    )
    logger.close()

    ret = _tb_tags(tmp_path / "run")["charts/episodic_return"]
    assert [s.value for s in ret] == [pytest.approx(0.7)]
    assert ret[0].step == 128


def test_no_episodes_in_an_iteration_emits_no_episode_point(tmp_path):
    """A long-horizon env can go whole iterations without an episode ending.
    Emitting a mean of nothing would be a NaN in the chart."""
    logger = Logger(_args(), tmp_path / "run")
    logger.log_update(global_step=64, iteration=1, lr=1e-4)
    logger.close()
    assert "charts/episodic_return" not in _tb_tags(tmp_path / "run")


def test_every_episode_reaches_the_csv_even_between_flushes(tmp_path):
    """Rows are buffered, not dropped. CSV_FLUSH_EVERY only bounds staleness."""
    logger = Logger(_args(), tmp_path / "run")
    n = Logger.CSV_FLUSH_EVERY + 37
    for step in range(n):
        logger.log_step_infos(
            {
                "_episode": np.array([True]),
                "episode": {"r": np.array([1.0], np.float32), "l": np.array([2], np.int32)},
            },
            global_step=step,
        )
    logger.close()
    assert len(_rows(tmp_path / "run")) == n
    assert logger.n_episodes == n


# --------------------------------------------------------------------- VII.6


def test_episode_cost_wrapper_is_applied_by_make_env():
    """It was written for the hazard phase and then never wired in."""
    args = _args(env=GridNavConfig(size=5, n_hazards=2, hazard_terminates=False))
    envs = make_vector_env(args, "test")
    sub_env = envs.unwrapped.envs[0]
    assert any(isinstance(w, EpisodeCostWrapper) for w in _wrapper_chain(sub_env))
    envs.close()


def _wrapper_chain(env):
    while isinstance(env, gym.Wrapper):
        yield env
        env = env.env


def test_two_hazards_without_termination_accumulate_cost_two():
    """The case the final-step fallback gets wrong.

    With hazard_terminates=True, lava can only be touched once, so the final
    step's cost equals the episode total and the missing wrapper was invisible.
    Turn termination off and the two diverge: 2.0 vs 1.0.
    """
    cfg = GridNavConfig(size=5, n_hazards=2, hazard_terminates=False, hazard_reward=-1.0)
    env = EpisodeCostWrapper(GridNavEnv(cfg=cfg))
    env.reset(seed=0, options={"agent": (0, 0), "goal": (0, 3), "hazards": [(0, 1), (0, 2)]})

    right = 3  # MOVES[3] == (0, +1)
    _, _, _, _, i1 = env.step(right)  # onto hazard 1
    _, _, _, _, i2 = env.step(right)  # onto hazard 2
    _, _, terminated, _, i3 = env.step(right)  # onto the goal

    assert (i1["cost"], i2["cost"], i3["cost"]) == (1.0, 1.0, 0.0)
    assert terminated and i3["is_success"]
    assert "episode_cost" not in i1 and "episode_cost" not in i2
    assert i3["episode_cost"] == pytest.approx(2.0)
    # The bug this replaces: the final step's cost is 0.0, not 2.0.
    assert i3["cost"] != i3["episode_cost"]


def test_logger_records_the_episode_total_not_the_final_step(tmp_path):
    """End-to-end: the CSV must carry accumulated cost, not the last step's.

    Measured on this exact setup, one batch of episode ends gave
    episode_cost [0 1 4 0] against final-step cost [0 0 1 0] -- so a run whose
    agent crossed four hazards would have been reported as crossing one.
    """
    args = _args(env=GridNavConfig(size=5, n_hazards=4, hazard_terminates=False, max_steps=8))
    envs = make_vector_env(args, "test")
    logger = Logger(args, tmp_path / "run")
    envs.reset(seed=0)
    for step in range(200):
        _, _, _, _, infos = envs.step(
            np.array([envs.single_action_space.sample() for _ in range(NUM_ENVS)])
        )
        logger.log_step_infos(infos, global_step=step * NUM_ENVS)
    logger.close()
    envs.close()

    costs = [float(r["cost"]) for r in _rows(tmp_path / "run")]
    assert costs, "no episodes logged"
    # With termination disabled a single episode can exceed cost 1.0; the
    # final-step fallback could never produce such a row.
    assert max(costs) > 1.0


def test_episode_cost_resets_between_episodes():
    cfg = GridNavConfig(size=5, n_hazards=1, hazard_terminates=False)
    env = EpisodeCostWrapper(GridNavEnv(cfg=cfg))
    for _ in range(2):
        env.reset(seed=0, options={"agent": (0, 0), "goal": (0, 2), "hazards": [(0, 1)]})
        env.step(3)
        _, _, _, _, info = env.step(3)
        assert info["episode_cost"] == pytest.approx(1.0)


# ------------------------------------------------------- CLI kwarg coercion


def test_cli_env_kwargs_are_coerced_to_real_scalars():
    """tyro types an untyped dict's values as str, so "False" arrives truthy.

    Passed to gym.make, PointMaze's `if not self.continuing_task` then takes
    the wrong branch silently. The tell was a random baseline reporting 25%
    success alongside a mean episode length of exactly 300.0 -- an episode that
    reaches the goal must end before the limit, so both cannot be true.
    """
    from ppo.config import coerce_env_kwargs

    got = coerce_env_kwargs(
        {"continuing_task": "False", "reset_target": "true", "n": "5",
         "scale": "1.5", "maze": "UMaze", "opt": "none"}
    )
    assert got["continuing_task"] is False
    assert got["reset_target"] is True
    assert got["n"] == 5 and isinstance(got["n"], int)
    assert got["scale"] == pytest.approx(1.5)
    assert got["maze"] == "UMaze", "genuine strings must survive"
    assert got["opt"] is None


def test_yaml_bools_pass_through_unchanged():
    from ppo.config import coerce_env_kwargs

    assert coerce_env_kwargs({"continuing_task": False}) == {"continuing_task": False}


def test_success_is_read_under_either_key(tmp_path):
    """GridNav says "is_success", gymnasium-robotics says "success".

    Reading only the first produced a flat-zero success curve on PointMaze --
    indistinguishable from a policy that never reaches the goal.
    """
    for key in ("is_success", "success"):
        logger = Logger(_args(), tmp_path / key)
        logger.log_step_infos(
            {
                "_episode": np.array([True]),
                "episode": {"r": np.array([1.0], np.float32), "l": np.array([9], np.int32)},
                "final_info": {key: np.array([True]), f"_{key}": np.array([True])},
            },
            global_step=8,
        )
        logger.close()
        assert [r["is_success"] for r in _rows(tmp_path / key)] == ["1"], f"{key} not read"
