"""Behavioural cloning onto the PPO policy network.

Week 3 Phase 2. The simplest thing that works, and deliberately so: the point of
this stage is a clean BC-only baseline (section 22 Baseline 2) and a checkpoint
that Phase 3 can hand to unchanged PPO.

THREE CONSTRAINTS THAT SHAPE EVERY DECISION HERE

1. **The network must be `ppo.core.ActorCritic`, unmodified.** Not a BC-specific
   model that is later ported. Phase 3's handoff is then a `state_dict` load and
   nothing in `ppo/` has to learn about BC. This module imports ActorCritic and
   `save_checkpoint`; it does not subclass or patch them.

2. **The checkpoint must be byte-compatible with `ppo/train.py`'s.** Same keys
   (`state_dict`, `args`, `global_step`, `obs_rms`), written by the same
   `ppo.utils.save_checkpoint`, so `scripts/eval.py --policy checkpoint` scores a
   BC policy on exactly the yardstick every trained policy in this project is
   scored on. A separate BC evaluator would drift within a day.

3. **Observation normalisation has to match, or the handoff is silent nonsense.**
   The PointMaze configs run `normalize_obs: true`, so PPO's policy consumes
   `(obs - mean)/sqrt(var + 1e-8)` clipped to +-10. BC therefore computes those
   statistics from the demonstration set, trains on the transformed inputs, and
   stores them under `obs_rms` exactly as `obs_rms_state()` would. Skipping this
   trains the network on a different input distribution than PPO will feed it,
   and the failure is silent: the weights load fine and simply describe the wrong
   function.

THE OBJECTIVE
Section 8 Approach 1, literally: maximise `log pi(a | s)` on demonstration pairs.
That is Gaussian MLE, so it fits `actor_logstd` as well as the mean -- the spread
of the demonstrator's actions about the network's prediction. The learned std is
REPORTED rather than clamped, because it is the quantity that decides how much
exploration PPO inherits in Phase 3, and pre-emptively pinning it would hide the
one number that matters for the handoff.

The critic is NOT trained here. Phase 2 is BC only; a value function fitted to
demonstration returns is a Phase 3 question (it changes what PPO inherits, so it
belongs in the arm that measures the handoff, not in the baseline).
"""

from __future__ import annotations

import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim

from bc.dataset import DemoDataset
from ppo.config import Args
from ppo.core import ActorCritic
from ppo.utils import save_checkpoint


def compute_obs_rms(obs: np.ndarray) -> dict:
    """Statistics in the shape `obs_rms_state()` produces and `eval.py` reads."""
    return {
        "mean": obs.mean(axis=0).astype(np.float64),
        "var": obs.var(axis=0).astype(np.float64),
        "count": float(len(obs)),
    }


def normalize(obs: np.ndarray, rms: dict, epsilon: float = 1e-8) -> np.ndarray:
    """Byte-for-byte the transform `scripts/eval.py::_ObsNormalizer` replays."""
    z = (np.asarray(obs, np.float64) - rms["mean"]) / np.sqrt(rms["var"] + epsilon)
    return np.clip(z, -10.0, 10.0).astype(np.float32)


class SafetyHead(torch.nn.Module):
    """Auxiliary constraint-risk head: P(this action is safe | state, action).

    Section 8 Approach 2 and section 10. It reads the ACTOR TRUNK's penultimate
    features (`agent.actor[:4]`, 64-d) rather than the raw observation, which is
    the whole point: the auxiliary gradient flows back into the shared trunk and
    shapes the representation the policy uses. A head on raw inputs would learn
    the same function and teach the policy nothing.

    It is DISCARDED before the checkpoint is written (section 10 Option 1), so the
    saved `state_dict` is a plain `ActorCritic` and the Phase 3 handoff still loads
    with `strict=True`. Nothing about PPO changes.

    Why the policy is not trained on violating ACTIONS while this head is:
    section 8 warns that imitating a violating trajectory teaches the policy to
    reproduce it. So the imitation loss sees only Dataset A, and the violations
    enter solely through this head -- the representation learns what unsafe looks
    like without the policy being asked to do it. Arm C (`--all-labels`) is the
    control that tests whether that caution is warranted.
    """

    def __init__(self, feat_dim: int = 64, act_dim: int = 2, hidden: int = 64):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(feat_dim + act_dim, hidden),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, 1),
        )

    def forward(self, feats, actions):
        return self.net(torch.cat([feats, actions], dim=-1)).squeeze(-1)


def returns_to_go(ds, gamma: float = 0.99) -> np.ndarray:
    """Discounted return from each transition to the end of its episode.

    The target for optional critic pretraining. Computed per episode over the
    STORED rewards, which already include any constraint penalty, so the value
    function BC hands PPO predicts the same quantity PPO's own critic will.

    Truncation is NOT bootstrapped here, unlike `compute_gae`: the demonstration
    set has no value function to bootstrap WITH. A truncated demonstration
    therefore gets a slightly pessimistic target. That is a real approximation and
    it is why value pretraining is measured as its own arm rather than assumed to
    help.
    """
    rew = ds.columns["reward"].astype(np.float64)
    eid = ds.columns["episode_id"]
    out = np.zeros_like(rew)
    start = 0
    for i in range(1, len(eid) + 1):
        if i == len(eid) or eid[i] != eid[start]:
            g = 0.0
            for j in range(i - 1, start - 1, -1):
                g = rew[j] + gamma * g
                out[j] = g
            start = i
    return out.astype(np.float32)


def episode_split(ds: DemoDataset, val_frac: float, seed: int):
    """Split by EPISODE, never by transition.

    Consecutive transitions inside one episode are near-duplicates -- the ball
    moves a few centimetres -- so a transition-level split puts almost the same
    state on both sides and the validation loss measures memorisation rather than
    generalisation. Section 19 makes the same argument at the level of
    environment geometries; this is the same error one scale down.
    """
    ids = np.array(sorted({e.episode_id for e in ds.episodes}))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * val_frac))) if val_frac > 0 else 0
    val_ids = set(ids[:n_val].tolist())
    is_val = np.isin(ds.columns["episode_id"], list(val_ids))
    return ~is_val, is_val


def drop_lidar(ds):
    """Truncate a Track B dataset back to the 8-float Track A observation.

    THE ABLATION THIS EXISTS FOR. Track B changes two things at once against Track A: the
    observation gains 16 ray channels AND training moves from one map to twenty. A good
    Track B number cannot be attributed to either without holding one fixed, and "it was
    just more maps" is by far the cheaper explanation to rule out.

    Slicing the SAME datasets rather than regenerating 8-d demonstrations is deliberate:
    it holds the maps, the pairs, the seeds, the demonstrator and every recorded action
    exactly constant, so the only difference between the two BC arms is what the policy is
    allowed to see. Regenerating would re-roll the goal jitter and quietly add a second
    variable to an ablation whose whole purpose is to have one.

    Safe because the lidar wrapper APPENDS (see envs/lidar.py): `obs[0:8]` is byte-identical
    to what the same rollout would have produced with the channel switched off.
    """
    k = 8
    cols = dict(ds.columns)
    if cols["obs"].shape[1] <= k:
        return ds
    cols["obs"] = cols["obs"][:, :k].copy()
    cols["next_obs"] = cols["next_obs"][:, :k].copy()
    meta = replace(ds.metadata, lidar={},
                   notes=(ds.metadata.notes + " | lidar channel DROPPED (8-d ablation)"))
    return DemoDataset(cols, ds.episodes, meta)


def assert_datasets_agree_on_the_observation(parts) -> None:
    """Refuse a mixture whose members were recorded under different observation contracts.

    A Track A dataset (8 floats) and a Track B one (8 + n_rays) have the same column NAMES
    and different widths, and numpy will happily stack neither -- but a mixture of two
    Track B sets generated with different `n_rays`, or one with the lidar off, produces
    arrays that differ only in a trailing dimension. Cloning on that teaches the policy a
    feature that means one thing in some rows and another in the rest.

    Cheap to check, and the failure it prevents is silent.
    """
    dims = {int(p.columns["obs"].shape[1]) for p in parts}
    if len(dims) > 1:
        raise ValueError(
            f"datasets disagree on observation width: {sorted(dims)}. A mixture must "
            f"share one observation contract."
        )
    lid = {tuple(sorted((p.metadata.lidar or {}).items())) for p in parts}
    if len(lid) > 1:
        raise ValueError(
            "datasets disagree on their lidar configuration; the ray channel would mean "
            "different things in different rows"
        )


def load_mixture(paths, max_episodes_per: int | None = None, seed: int = 0,
                 drop_lidar_channel: bool = False):
    """Concatenate several demonstration sets into one training mixture.

    The section 19 environment-level split needs BC trained on a MIXTURE of maps
    and evaluated on a held-out one. `DemoDataset.concat` renumbers episode ids so
    two maps' episode 0 do not collide.

    `max_episodes_per` is what makes the section 16 question answerable. A
    3-map mixture has ~3x the transitions of one map, so a naive comparison
    confounds DIVERSITY with QUANTITY -- and "more data helps" is not the claim
    under test. Capping episodes per source lets a mixture be built at the same
    total size as a single-map set, so the only thing that differs is where the
    demonstrations came from.

    Episodes are sampled with a fixed RNG rather than taking the first N, because
    the generator emits modes in order (expert, then blind, then noisy, then
    detour) and a prefix would silently select only the first mode.
    """
    from bc.dataset import DemoDataset

    rng = np.random.default_rng(seed)
    parts = []
    for p in paths:
        ds = DemoDataset.load(p)
        if max_episodes_per is not None:
            ids = np.array(sorted({e.episode_id for e in ds.episodes}))
            if len(ids) > max_episodes_per:
                keep = set(rng.choice(ids, size=max_episodes_per, replace=False).tolist())
                ds = ds.select(np.isin(ds.columns["episode_id"], list(keep)))
        parts.append(ds)
    if drop_lidar_channel:
        parts = [drop_lidar(p) for p in parts]
    assert_datasets_agree_on_the_observation(parts)
    return parts[0] if len(parts) == 1 else DemoDataset.concat(parts)


def train_bc(
    dataset_path: str | Path,
    out: str | Path,
    *,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-3,
    val_frac: float = 0.1,
    seed: int = 0,
    positive_only: bool = True,
    fit_value: bool = False,
    aux_safety: bool = False,
    aux_coef: float = 1.0,
    fixed_logstd: float | None = None,
    gamma: float = 0.99,
    hidden: int = 64,
    torch_threads: int = 2,
    log_every: int = 5,
    verbose: bool = True,
    max_episodes_per: int | None = None,
    drop_lidar_channel: bool = False,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(torch_threads)

    paths = [dataset_path] if isinstance(dataset_path, (str, Path)) else list(dataset_path)
    ds = load_mixture(paths, max_episodes_per=max_episodes_per, seed=seed,
                      drop_lidar_channel=drop_lidar_channel)
    full_n = len(ds)
    # With the auxiliary head on, the FULL set is kept: the imitation loss is
    # masked to Dataset A below, while the safety head sees every transition.
    # Dropping the violations here would leave the head nothing to learn from.
    imitate_mask = None
    if aux_safety:
        keep = {e.episode_id for e in ds.episodes
                if e.success and e.total_cost == 0.0 and not e.unavoidable}
        imitate_mask = np.isin(ds.columns["episode_id"], list(keep))
    elif positive_only:
        ds = ds.positive_only()
    if len(ds) == 0:
        raise SystemExit(
            f"{dataset_path} has no usable transitions after filtering "
            f"(positive_only={positive_only})"
        )

    obs_all = ds.columns["obs"].astype(np.float64)
    act_all = ds.columns["action"].astype(np.float32)
    tr_mask, va_mask = episode_split(ds, val_frac, seed)

    # Statistics from the TRAINING split only. Computing them over the whole set
    # leaks validation information into the input transform -- a small leak, but
    # the validation number is the only evidence that BC generalises at all.
    rms = compute_obs_rms(obs_all[tr_mask])
    X = torch.as_tensor(normalize(obs_all, rms))
    A = torch.as_tensor(act_all)
    Xtr, Atr, Xva, Ava = X[tr_mask], A[tr_mask], X[va_mask], A[va_mask]

    obs_dim, act_dim = X.shape[1], A.shape[1]
    agent = ActorCritic(obs_dim, act_dim, hidden=hidden, continuous=True)

    # WEEK 3 P0 DIAGNOSTIC (action-std sweep).
    #
    # By default BC fits `actor_logstd` by maximum likelihood along with the mean,
    # and it converges to sigma ~= 0.20-0.35 -- the spread of the demonstrator's
    # actions about the network's prediction. That value is then what PPO
    # INHERITS as its exploration scale, and it is the leading untested
    # explanation for why PPO degrades a good BC policy (hypothesis H2).
    #
    # `fixed_logstd` pins sigma to a chosen constant and holds it OUT of the
    # optimiser, so BC fits only the mean. The NLL then reduces to
    # MSE/(2*sigma^2) + const, i.e. plain weighted regression -- the mean fit is
    # unchanged up to a scalar on the gradient.
    #
    # THIS IS AN INITIALISATION CHANGE, NOT A PPO CHANGE. Nothing in `ppo/` is
    # touched: PPO still treats `actor_logstd` as a free parameter and still
    # trains it with the identical update. The only difference is the value it
    # starts from.
    frozen_logstd = fixed_logstd is not None
    if frozen_logstd:
        with torch.no_grad():
            agent.actor_logstd.fill_(float(np.log(fixed_logstd)))
        agent.actor_logstd.requires_grad_(False)

    head = SafetyHead(hidden, act_dim, hidden) if aux_safety else None
    params = [p for p in agent.parameters() if p.requires_grad]
    params += list(head.parameters()) if head else []
    opt = optim.Adam(params, lr=lr, eps=1e-5)

    if aux_safety:
        # Label: 1 = safe. `violation` is recorded on the state REACHED, so this
        # is exactly "did taking this action from this state end up in a region".
        unsafe = torch.as_tensor(ds.columns["violation"].astype(np.float32))
        IM = torch.as_tensor(imitate_mask)
        IMtr, IMva = IM[tr_mask], IM[va_mask]
        Utr, Uva = unsafe[tr_mask], unsafe[va_mask]

    # Optional critic pretraining. Phase 2 left the critic random on purpose;
    # Phase 3 measures whether handing PPO a fitted value function helps, since
    # the first updates otherwise push advantages from a useless critic into a
    # good policy.
    R = torch.as_tensor(returns_to_go(ds, gamma)) if fit_value else None
    Rtr, Rva = (R[tr_mask], R[va_mask]) if fit_value else (None, None)

    def nll(xb, ab, mask=None):
        _a, logp, _ent, _v = agent.get_action_and_value(xb, ab)
        if mask is None:
            return -logp.mean()
        if mask.sum() == 0:
            return logp.sum() * 0.0
        return -(logp * mask).sum() / mask.sum()

    def aux_loss(xb, ab, ub):
        feats = agent.actor[:4](xb)
        logit = head(feats, ab)
        return torch.nn.functional.binary_cross_entropy_with_logits(logit, ub)

    def value_mse(xb, rb):
        return ((agent.get_value(xb).squeeze(-1) - rb) ** 2).mean()

    history = []
    n = len(Xtr)
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        agent.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            loss = nll(Xtr[idx], Atr[idx], IMtr[idx] if aux_safety else None)
            if aux_safety:
                loss = loss + aux_coef * aux_loss(Xtr[idx], Atr[idx], Utr[idx])
            if fit_value:
                # Separate trunks (ActorCritic does not share), so this term
                # touches only critic parameters -- the BC objective on the actor
                # is unchanged whether or not value fitting is on.
                loss = loss + value_mse(Xtr[idx], Rtr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        train_nll = tot / max(n, 1)

        agent.eval()
        with torch.no_grad():
            val_nll = float(nll(Xva, Ava, IMva if aux_safety else None)) if len(Xva) else float("nan")
            # MSE of the deterministic action is what evaluation actually uses,
            # and unlike NLL it does not move when the fitted std moves.
            val_mse = (
                float(((agent.actor(Xva) - Ava) ** 2).mean()) if len(Xva) else float("nan")
            )
        history.append({"epoch": ep, "train_nll": train_nll, "val_nll": val_nll, "val_mse": val_mse})
        if verbose and (ep % log_every == 0 or ep == 1 or ep == epochs):
            std = agent.actor_logstd.detach().exp().numpy().reshape(-1)
            print(
                f"  epoch {ep:3d}  train_nll={train_nll:8.4f}  val_nll={val_nll:8.4f}  "
                f"val_mse={val_mse:7.4f}  std={np.round(std, 3).tolist()}"
            )

    # An Args carrying what evaluation needs to rebuild the task. The dataset's
    # own metadata is the source, so a checkpoint cannot disagree with the data
    # it was cloned from.
    args = Args()
    # For a mixture the checkpoint's env_id names the FIRST source. That is
    # deliberate and harmless: a mixture policy is only ever evaluated through
    # `scripts/eval_transfer.py`, which requires the target map to be named
    # explicitly, precisely so a multi-map policy cannot be silently scored on
    # one map and reported as general.
    args.env_id = ds.metadata.env_id
    # Every PointMaze config in this project sets this, and it is not cosmetic:
    # continuing_task=True means episodes never terminate, so a checkpoint
    # evaluated without it is scored on a different task.
    #
    # The dataset's own env_kwargs are layered ON TOP, and that is load-bearing on
    # the ppo_sr mazes: their layout lives ENTIRELY in `env_kwargs["maze_map"]` (the
    # `-Large-` in the env id is cosmetic, only the reward type comes from it), and
    # `max_episode_steps` is 250 rather than the registered 800. Hardcoding only
    # `continuing_task` -- as this line did until the maze_map bug -- silently
    # rebuilt every BC checkpoint on the STOCK PointMaze_Large layout at evaluation
    # time: a different maze, a different horizon, and a plausible-looking number.
    # `continuing_task` stays first so a dataset cannot override it to True.
    args.env_kwargs = {"continuing_task": False, **dict(ds.metadata.env_kwargs)}
    args.normalize_obs = True
    args.exp_name = (
        f"bc_{Path(paths[0]).stem}" if len(paths) == 1
        else f"bcmix{len(paths)}_{Path(paths[0]).stem}"
    )
    args.seed = seed
    if ds.metadata.constraint:
        from envs.continuous_constraints import ContinuousConstraintConfig

        args.cconstraint = ContinuousConstraintConfig(**ds.metadata.constraint)
    # The observation contract travels with the checkpoint for the same reason
    # `env_kwargs` does: evaluation rebuilds the env from `args`, and a Track B policy
    # scored without its ray channel is fed an 8-float observation into a 24-float first
    # layer -- which does not even fail loudly, it fails at load with a shape error only
    # because the widths differ. Recording it makes eval reconstruct the right env.
    if ds.metadata.lidar:
        from envs.lidar import LidarConfig

        args.lidar = LidarConfig(**ds.metadata.lidar)
    # BC consumed no environment steps, which is the whole point of the baseline.
    # `finalize()` is deliberately NOT called: it would reject total_timesteps=0
    # as "zero updates", a check that is meaningful for PPO and meaningless here.
    # Evaluation reads only env_id / env_kwargs / cconstraint / normalize_obs.
    args.total_timesteps = 0

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(out, agent, args, global_step=0, obs_rms=rms)

    std = agent.actor_logstd.detach().exp().numpy().reshape(-1).tolist()
    aux_auc = None
    if aux_safety and len(Xva):
        with torch.no_grad():
            p = torch.sigmoid(head(agent.actor[:4](Xva), Ava)).numpy()
        y = Uva.numpy()
        if 0 < y.sum() < len(y):  # AUC of the safety classifier on held-out episodes
            order = np.argsort(p)
            r = np.empty(len(p)); r[order] = np.arange(1, len(p) + 1)
            n1 = float(y.sum()); n0 = float(len(y) - n1)
            aux_auc = float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))

    # Restore trainability before saving: PPO must receive a parameter it can
    # train, exactly as it would from a normal BC checkpoint. Only the VALUE is
    # the experimental variable.
    if frozen_logstd:
        agent.actor_logstd.requires_grad_(True)

    summary = {
        "fixed_logstd": fixed_logstd,
        "aux_safety": aux_safety,
        "aux_auc": aux_auc,
        "fit_value": fit_value,
        "dataset": [str(p) for p in paths],
        "max_episodes_per": max_episodes_per,
        "transitions_total": full_n,
        "transitions_used": len(ds),
        "episodes_used": len(ds.episodes),
        "train_transitions": int(tr_mask.sum()),
        "val_transitions": int(va_mask.sum()),
        "epochs": epochs,
        "final_train_nll": history[-1]["train_nll"],
        "final_val_nll": history[-1]["val_nll"],
        "final_val_mse": history[-1]["val_mse"],
        "learned_std": std,
        "wall_seconds": time.perf_counter() - t0,
        "checkpoint": str(out),
        "history": history,
    }
    return summary


def main() -> None:
    import argparse
    import json

    p = argparse.ArgumentParser(description="Behavioural cloning onto ppo.core.ActorCritic")
    p.add_argument("--dataset", required=True, nargs="+",
                   help="one or more .npz sets; several are concatenated into a mixture")
    p.add_argument("--max-episodes-per", type=int, default=None,
                   help="cap episodes taken from EACH dataset, so a mixture can be "
                        "built at the same total size as a single-map set "
                        "(separates diversity from quantity)")
    p.add_argument("--out", required=True, help="checkpoint path, e.g. runs/<id>/model.pt")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fixed-logstd", type=float, default=None,
                   help="pin the Gaussian sigma to this value instead of fitting it "
                        "by MLE (week-3 P0 action-std diagnostic). Initialisation "
                        "only -- PPO still trains the parameter.")
    p.add_argument("--aux-safety", action="store_true",
                   help="train an auxiliary P(safe|state,action) head on ALL data "
                        "while imitating only Dataset A (section 8 Approach 2). "
                        "The head shapes the shared trunk and is discarded before "
                        "the checkpoint is written.")
    p.add_argument("--aux-coef", type=float, default=1.0)
    p.add_argument("--fit-value", action="store_true",
                   help="also fit the critic to discounted demonstration returns")
    p.add_argument("--drop-lidar", action="store_true",
                   help="truncate the observation back to the 8-float Track A prefix. "
                        "The ablation that separates 'more maps' from 'more observation' "
                        "-- see bc/train.py::drop_lidar.")
    p.add_argument("--all-labels", action="store_true",
                   help="train on every transition, not just Dataset A "
                        "(this is naive BC on violating actions -- section 8 warns "
                        "against it, so it is opt-in and reported as its own arm)")
    p.add_argument("--torch-threads", type=int, default=2)
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()

    summary = train_bc(
        a.dataset, a.out, epochs=a.epochs, batch_size=a.batch_size, lr=a.lr,
        val_frac=a.val_frac, seed=a.seed, positive_only=not a.all_labels,
        fit_value=a.fit_value, max_episodes_per=a.max_episodes_per,
        aux_safety=a.aux_safety, aux_coef=a.aux_coef, fixed_logstd=a.fixed_logstd,
        torch_threads=a.torch_threads, verbose=not a.quiet,
        drop_lidar_channel=a.drop_lidar,
    )
    # Section 23: every run directory is self-describing.
    run_dir = Path(a.out).parent
    (run_dir / "bc_summary.json").write_text(json.dumps(summary, indent=2))
    (run_dir / "seed.txt").write_text(str(a.seed))
    try:
        import subprocess

        (run_dir / "git_commit.txt").write_text(
            subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        )
    except Exception:
        pass
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
