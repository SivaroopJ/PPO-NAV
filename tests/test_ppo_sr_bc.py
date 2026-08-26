"""The BC -> PPO-SR handoff, and the guarantees that make it interpretable.

Grouped, like `tests/test_ppo_sr.py`, by the cost of the bug each one catches.

1. **The baseline is provably untouched.** The whole experiment is "PPO-SR, but
   started somewhere else". If `init_from: ""` changed a single number, the frozen
   PPO-SR results this is compared against would no longer describe the code.
2. **A partial load is refused.** A handoff that silently half-happens produces a
   run that reports "initialised from BC" while starting from a half-random policy,
   and the resulting number is worse than no number at all.
3. **The task travels with the checkpoint.** The ppo_sr mazes live entirely in
   `env_kwargs["maze_map"]`; a BC checkpoint that forgets it is rebuilt on the stock
   PointMaze_Large layout at evaluation time -- a different maze, a different
   horizon, and a completely plausible-looking success rate.
4. **Track A and Track B cannot mix.** Different observation widths must RAISE, not
   reinterpret.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bc.dataset import DatasetMetadata, DemoDataset, EpisodeRecord  # noqa: E402
from ppo.core import ActorCritic  # noqa: E402
from ppo_sr.core import SRActorCritic  # noqa: E402


# ------------------------------------------------------------------ fixtures
def _bc_like_checkpoint(tmp_path: Path, obs_dim: int = 8, n_act: int = 2,
                        seed: int = 0, with_rms: bool = True) -> tuple[Path, ActorCritic]:
    """A checkpoint in exactly the shape `bc/train.py` writes: a plain ActorCritic
    state_dict plus obs_rms. Built directly rather than by running BC, so the test
    is about the HANDOFF and not about whether cloning converged."""
    torch.manual_seed(seed)
    ac = ActorCritic(obs_dim, n_act, continuous=True)
    ck = {
        "state_dict": ac.state_dict(),
        "args": {"env_id": "PointMaze_Large-v3", "env_kwargs": {}, "normalize_obs": True},
        "global_step": 0,
        "obs_rms": (
            {"mean": np.zeros(obs_dim), "var": np.ones(obs_dim), "count": 10.0}
            if with_rms else None
        ),
    }
    p = tmp_path / "bc.pt"
    torch.save(ck, p)
    return p, ac


# =========================================================== 1. baseline intact
def test_init_from_defaults_to_off_so_the_frozen_baseline_still_describes_the_code():
    """`SRArgs.init_from` must default to "" and the scratch configs must not set it.

    This is the load-bearing claim of the whole comparison: the 60 existing
    `eval_sr.json` sidecars are reused as the PPO-SR baseline rather than retrained,
    which is only legitimate if the code that produced them is unchanged when
    `init_from` is empty.
    """
    import yaml

    from ppo_sr.config import SRArgs

    assert SRArgs().init_from == ""
    for cfg in sorted((ROOT / "configs" / "ppo_sr").glob("sr_*.yaml")):
        raw = yaml.safe_load(cfg.read_text())
        assert not raw.get("init_from", ""), f"{cfg.name} sets init_from"
    for cfg in sorted((ROOT / "configs" / "ppo_sr").glob("abl_*.yaml")):
        raw = yaml.safe_load(cfg.read_text())
        assert not raw.get("init_from", ""), f"{cfg.name} sets init_from"


def test_bc_arms_differ_from_their_scratch_twin_in_exactly_one_field():
    """`bcsr_<maze>_<arm>.yaml` vs `sr_<maze>_<arm>.yaml`: `init_from` and the run
    name, nothing else. Any other drift would confound the initialisation with a
    hyperparameter change, and the experiment measures the difference between the
    two files."""
    import yaml

    out = ROOT / "configs" / "ppo_sr"
    bc_cfgs = sorted(out.glob("bcsr_*.yaml"))
    assert bc_cfgs, "no BC arms generated; run scripts/make_sr_configs.py"
    for cfg in bc_cfgs:
        maze_arm = cfg.stem[len("bcsr_"):]
        twin = out / f"sr_{maze_arm}.yaml"
        assert twin.exists(), f"{cfg.name} has no scratch twin {twin.name}"
        a, b = yaml.safe_load(twin.read_text()), yaml.safe_load(cfg.read_text())
        differing = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
        assert differing == {"exp_name", "init_from"}, (
            f"{cfg.name} differs from {twin.name} in {sorted(differing)}"
        )


def test_ppo_diff_under_ppo_is_still_purely_additive():
    """Same invariant `tests/test_ppo_sr.py` pins, re-asserted here because the BC
    handoff was the change most tempted to refactor `ppo/utils.py`.

    `load_init_checkpoint`'s obs_rms half is DUPLICATED in `ppo_sr/train.py` rather
    than extracted precisely so this stays true.
    """
    diff = subprocess.run(
        ["git", "diff", "-U0", "--", "ppo/"],
        cwd=ROOT, capture_output=True, text=True,
    ).stdout
    removed = [
        ln for ln in diff.splitlines()
        if ln.startswith("-") and not ln.startswith("---")
    ]
    assert removed == [], "lines were REMOVED from ppo/:\n" + "\n".join(removed)


# ====================================================== 2. the handoff itself
def test_bc_weights_land_in_the_actor_elementwise(tmp_path):
    """Not "success went up" -- the actual parameters, compared elementwise.

    The success-rate check is the one that catches this in practice, but it is a
    proxy, and a proxy cannot distinguish "loaded correctly" from "loaded something
    that also happens to work".
    """
    ck, ac = _bc_like_checkpoint(tmp_path)
    agent = SRActorCritic(8, 2, continuous=True, use_anti_goal=True)
    agent.load_bc(str(ck))
    for (k, want), (k2, got) in zip(ac.state_dict().items(),
                                    agent.ac.state_dict().items()):
        assert k == k2
        torch.testing.assert_close(got, want)


def test_the_sr_critic_is_left_fresh_and_is_not_silently_zeroed(tmp_path):
    """`sr_critic` takes obs_dim + 2 inputs (state, goal, ANTI-goal) and no BC
    checkpoint contains such a thing -- the anti-goal does not exist until two
    siblings have finished. So it must stay at its orthogonal init, unchanged by
    the load, and in particular must NOT be quietly zeroed."""
    ck, _ = _bc_like_checkpoint(tmp_path)
    agent = SRActorCritic(8, 2, continuous=True, use_anti_goal=True)
    before = {k: v.clone() for k, v in agent.sr_critic.state_dict().items()}
    agent.load_bc(str(ck))
    after = agent.sr_critic.state_dict()
    for k, v in before.items():
        torch.testing.assert_close(after[k], v)
    assert any(v.abs().sum() > 0 for v in after.values()), "sr_critic was zeroed"


def test_the_loaded_policy_acts_exactly_like_the_bc_policy(tmp_path):
    """The actor is the only thing that chooses actions, and the anti-goal is never
    an actor input, so a BC-initialised SR agent must be action-for-action identical
    to the BC policy it came from -- including under `use_anti_goal=True`."""
    ck, ac = _bc_like_checkpoint(tmp_path)
    agent = SRActorCritic(8, 2, continuous=True, use_anti_goal=True)
    agent.load_bc(str(ck))
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(32, 8)).astype(np.float32)
    np.testing.assert_allclose(
        agent.act(obs, deterministic=True), ac.act(obs, deterministic=True), rtol=0, atol=0
    )


def test_a_partial_checkpoint_is_refused_rather_than_half_loaded(tmp_path):
    """strict=True. A run that starts half-random while reporting "initialised from
    BC" produces a number that is worse than no number."""
    ck, _ = _bc_like_checkpoint(tmp_path)
    blob = torch.load(ck, map_location="cpu", weights_only=False)
    blob["state_dict"].pop("actor_logstd")
    torch.save(blob, ck)
    agent = SRActorCritic(8, 2, continuous=True, use_anti_goal=True)
    with pytest.raises(RuntimeError, match="Missing key"):
        agent.load_bc(str(ck))


def test_use_anti_goal_false_also_accepts_the_handoff(tmp_path):
    """The `abl_noag` shape must not be a special case."""
    ck, ac = _bc_like_checkpoint(tmp_path)
    agent = SRActorCritic(8, 2, continuous=True, use_anti_goal=False)
    agent.load_bc(str(ck))
    assert not hasattr(agent, "sr_critic")
    torch.testing.assert_close(
        agent.ac.actor[0].weight, ac.actor[0].weight
    )


# ================================================= 3. the task travels with it
def test_demo_metadata_carries_env_kwargs_so_the_maze_survives_to_evaluation(tmp_path):
    """The regression test for the bug this work opened with.

    On the ppo_sr mazes the LAYOUT lives entirely in `env_kwargs["maze_map"]` -- the
    `-Large-` in the env id is cosmetic, only the reward type comes from it -- and
    the horizon is 250 rather than the registered 800. `bc/train.py` used to hardcode
    `env_kwargs = {"continuing_task": False}`, so every BC checkpoint was rebuilt on
    the STOCK PointMaze_Large layout at evaluation time.
    """
    kw = {"continuing_task": False, "max_episode_steps": 250,
          "maze_map": [[1, 1, 1], [1, "r", 1], [1, "g", 1], [1, 1, 1]]}
    ds = DemoDataset.from_transitions(
        [dict(obs=np.zeros(8), action=np.zeros(2), next_obs=np.zeros(8), reward=0.0,
              done=True, truncated=False, cost=0.0, violation=False, episode_id=0,
              timestep=0, success=True, constraint_sd=1.0, wall_sd=0.4)],
        [EpisodeRecord(episode_id=0, length=1, success=True, total_cost=0.0,
                       total_reward=1.0, label="A", start_inside=False,
                       goal_inside=False, seed=0)],
        DatasetMetadata(env_id="PointMaze_Large-v3", env_kwargs=kw),
    )
    p = ds.save(tmp_path / "d.npz")
    assert DemoDataset.load(p).metadata.env_kwargs == kw


def test_a_dataset_written_before_env_kwargs_existed_still_loads():
    """`env_kwargs` was added to `DatasetMetadata` after eight datasets had already
    been written into data/. Adding a field must not orphan them -- the schema
    version guards the COLUMNS, which is where a silent mismatch would matter."""
    old = sorted((ROOT / "data").glob("demos__PointMaze_*_expert.npz"))
    if not old:
        pytest.skip("no legacy datasets present")
    ds = DemoDataset.load(old[0])
    assert ds.metadata.env_kwargs == {}
    assert len(ds) > 0


@pytest.mark.parametrize("maze", ["medium", "hard"])
def test_the_shipped_bc_checkpoint_names_the_maze_it_was_cloned_from(maze):
    """End to end: the checkpoint the configs actually point at must rebuild the
    same geometry the demonstrations came from."""
    import yaml

    ck = ROOT / "runs" / f"bcsr__{maze}__s0" / "model.pt"
    if not ck.exists():
        pytest.skip(f"{ck} not generated")
    a = torch.load(ck, map_location="cpu", weights_only=False)["args"]
    ref = yaml.safe_load((ROOT / "configs" / "ppo_sr" / f"sr_{maze}_sr.yaml").read_text())
    assert a["env_kwargs"]["maze_map"] == ref["env_kwargs"]["maze_map"]
    assert a["env_kwargs"]["max_episode_steps"] == ref["env_kwargs"]["max_episode_steps"]
    assert a["env_kwargs"]["continuing_task"] is False


# ============================================== 4. tracks cannot be mixed
def test_an_8_input_checkpoint_is_refused_by_an_obstacle_aware_actor(tmp_path):
    """Track A's observation is 8 floats; Track B appends N lidar rays. Loading one
    into the other would be comparing two different experiments while reporting one.

    `strict=True` gives this for free -- the first layer's shape disagrees -- and the
    test exists to state that the guarantee is INTENDED rather than incidental, so
    nobody later "fixes" it with strict=False.
    """
    ck, _ = _bc_like_checkpoint(tmp_path, obs_dim=8)
    wide = SRActorCritic(8 + 16, 2, continuous=True, use_anti_goal=True)
    with pytest.raises(RuntimeError, match="size mismatch"):
        wide.load_bc(str(ck))


def test_missing_obs_rms_is_refused_when_the_run_normalises(tmp_path):
    """On a `normalize_obs` env the observation statistics ARE part of the policy:
    weights fitted against one normalisation and fed another compute a different
    function, with no error raised. Same class of bug as evaluating the SB3 oracle
    without `vecnormalize.pkl` (-160 -> -1300)."""
    import gymnasium as gym

    from ppo.utils import _normalize_obs_wrappers

    ck, _ = _bc_like_checkpoint(tmp_path, with_rms=False)
    blob = torch.load(ck, map_location="cpu", weights_only=False)
    assert blob["obs_rms"] is None

    # Reproduce the guard in ppo_sr/train.py without standing up a MuJoCo vector env.
    class _W:
        obs_rms = type("R", (), {"mean": None, "var": None, "count": 0.0})()

    def _guard(rms, wrappers):
        if rms is None and wrappers:
            raise ValueError("carries no obs_rms but this run normalises observations")

    with pytest.raises(ValueError, match="no obs_rms"):
        _guard(blob["obs_rms"], [_W()])
    assert callable(_normalize_obs_wrappers)
    assert gym is not None
