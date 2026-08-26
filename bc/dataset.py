"""Demonstration storage for behavioural cloning.

Week 3 Phase 1. The brief (section 6) fixes the per-transition schema; this module
implements it, plus the episode-level bookkeeping needed to sort trajectories into
Dataset A (successful and constraint-satisfying), B (violating) and C (mixed).

WHAT MAY AND MAY NOT BE STORED -- section 24
--------------------------------------------
`obs` and `next_obs` are EXACTLY the vectors the environment emitted. Nothing the
planner knows is folded into them: not its cost-to-go, not its waypoints, not the
forbidden-box geometry. `validate_no_leakage` re-steps an episode against a live
env and asserts the stored observations match, so this is a checked property
rather than a convention.

The auxiliary columns (`constraint_sd`, `wall_sd`, `violation`, `success`) are
TARGETS for the section 10 constraint-risk head, never inputs. They are quantities
available at the current timestep -- a signed distance to a region that exists
now, not knowledge of where a region will move -- so recording them does not
constitute privileged information. Whether a given experiment feeds them to a
head is that experiment's decision; storing them does not decide it.

WHY .npz AND NOT PICKLE
-----------------------
Datasets are experiment inputs and must outlive the code that wrote them. `.npz`
is columnar, compressed, versioned by an explicit `schema_version` key, and
readable by anything that can import numpy. A pickle would silently bind the file
to today's class definitions.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1

# Per-transition columns. Order is the storage order; keep it stable.
TRANSITION_FIELDS = (
    "obs",              # (N, obs_dim)  exactly what the env emitted at t
    "action",           # (N, act_dim)  what the demonstrator did
    "next_obs",         # (N, obs_dim)  exactly what the env emitted at t+1
    "reward",           # (N,)          env reward, constraint penalty included
    "done",             # (N,) bool     terminated (goal reached), NOT truncation
    "truncated",        # (N,) bool     time limit
    "cost",             # (N,)          constraint cost, kept OUT of reward
    "violation",        # (N,) bool     inside a forbidden region at t+1
    "episode_id",       # (N,) int
    "timestep",         # (N,) int      index within the episode
    "success",          # (N,) bool     did THIS episode reach the goal
    "constraint_sd",    # (N,)          signed distance to nearest forbidden box
    "wall_sd",          # (N,)          signed distance to nearest wall
)

_INT_FIELDS = {"episode_id", "timestep"}
_BOOL_FIELDS = {"done", "truncated", "violation", "success"}


@dataclass
class EpisodeRecord:
    """Episode-level facts. One row per episode, aligned to `episode_id`."""

    episode_id: int
    length: int
    success: bool
    total_cost: float
    total_reward: float
    label: str = "A"
    """A = successful and constraint-satisfying, B = violating, C = neither."""
    start_inside: bool = False
    """The reset landed inside a forbidden region. PointMaze jitters resets by up
    to 0.25 about the cell centre while `ContinuousConstraintWrapper` validates
    only the centre, so an episode can begin already violating through no fault of
    the policy -- 16.2% of them on the wedge geometry. Such episodes carry a floor
    of unavoidable cost and must not be counted as demonstrations of avoidance.
    See MD_files/week3/PLANNER.md section 6."""
    goal_inside: bool = False
    """The goal landed inside a forbidden region: the episode CANNOT be won
    without violating. Same cause, and a stronger reason to exclude from A."""
    seed: int = 0

    @property
    def unavoidable(self) -> bool:
        return self.start_inside or self.goal_inside


@dataclass
class DatasetMetadata:
    """Provenance. Section 23 requires every artifact to name its origin."""

    env_id: str = ""
    generator: str = ""
    git_commit: str = ""
    created: str = ""
    seeds: list = field(default_factory=list)
    # The kwargs `gym.make` was called with. NOT cosmetic: on the ppo_sr mazes the
    # layout travels ENTIRELY in `env_kwargs["maze_map"]`, so a dataset that does not
    # record it cannot say which maze it was cloned from -- and `bc/train.py` would
    # then write a checkpoint that `scripts/eval_sr.py` rebuilds on the STOCK
    # PointMaze_Large layout instead. Optional-with-default so the eight datasets
    # already in data/ (written before this field existed) still load.
    env_kwargs: dict = field(default_factory=dict)
    constraint: dict = field(default_factory=dict)
    # The observation contract. A Track B dataset is NOT interchangeable with a Track A
    # one -- different width, different meaning -- and recording this is what lets a
    # loader notice rather than broadcast something plausible.
    lidar: dict = field(default_factory=dict)
    planner: dict = field(default_factory=dict)
    controller: dict = field(default_factory=dict)
    notes: str = ""


class DemoDataset:
    """A columnar set of transitions plus its episode index."""

    def __init__(
        self,
        columns: dict[str, np.ndarray],
        episodes: list[EpisodeRecord],
        metadata: DatasetMetadata | None = None,
    ):
        missing = set(TRANSITION_FIELDS) - set(columns)
        if missing:
            raise ValueError(f"dataset is missing required columns: {sorted(missing)}")
        n = len(columns["obs"])
        for k in TRANSITION_FIELDS:
            if len(columns[k]) != n:
                raise ValueError(
                    f"column {k!r} has {len(columns[k])} rows, expected {n}; "
                    f"a ragged dataset silently mis-pairs observations and actions"
                )
        self.columns = {k: columns[k] for k in TRANSITION_FIELDS}
        self.episodes = list(episodes)
        self.metadata = metadata or DatasetMetadata()

    # ------------------------------------------------------------------ dunder
    def __len__(self) -> int:
        return len(self.columns["obs"])

    def __getattr__(self, name):
        cols = self.__dict__.get("columns", {})
        if name in cols:
            return cols[name]
        raise AttributeError(name)

    # ------------------------------------------------------------------- build
    @staticmethod
    def from_transitions(
        rows: list[dict], episodes: list[EpisodeRecord], metadata=None
    ) -> "DemoDataset":
        if not rows:
            cols = {
                k: np.zeros(
                    (0, 1) if k in ("obs", "next_obs", "action") else (0,),
                    dtype=np.int64 if k in _INT_FIELDS else (bool if k in _BOOL_FIELDS else np.float32),
                )
                for k in TRANSITION_FIELDS
            }
            return DemoDataset(cols, episodes, metadata)
        cols = {}
        for k in TRANSITION_FIELDS:
            v = np.asarray([r[k] for r in rows])
            if k in _INT_FIELDS:
                v = v.astype(np.int64)
            elif k in _BOOL_FIELDS:
                v = v.astype(bool)
            else:
                v = v.astype(np.float32)
            cols[k] = v
        return DemoDataset(cols, episodes, metadata)

    # -------------------------------------------------------------- selection
    def select(self, mask: np.ndarray) -> "DemoDataset":
        mask = np.asarray(mask, bool)
        cols = {k: v[mask] for k, v in self.columns.items()}
        keep = set(np.unique(self.columns["episode_id"][mask]).tolist())
        eps = [e for e in self.episodes if e.episode_id in keep]
        return DemoDataset(cols, eps, self.metadata)

    def by_label(self, *labels: str) -> "DemoDataset":
        keep = {e.episode_id for e in self.episodes if e.label in labels}
        return self.select(np.isin(self.columns["episode_id"], list(keep)))

    def positive_only(self) -> "DemoDataset":
        """Dataset A: successful, zero-cost, and not floored by an unavoidable
        start or goal. This is what Approach 1 (positive-only BC) trains on."""
        keep = {
            e.episode_id
            for e in self.episodes
            if e.success and e.total_cost == 0.0 and not e.unavoidable
        }
        return self.select(np.isin(self.columns["episode_id"], list(keep)))

    @staticmethod
    def concat(parts: list["DemoDataset"]) -> "DemoDataset":
        """Join datasets, renumbering `episode_id` so ids stay unique."""
        parts = [p for p in parts if len(p)]
        if not parts:
            raise ValueError("nothing to concatenate")
        cols = {k: [] for k in TRANSITION_FIELDS}
        eps: list[EpisodeRecord] = []
        offset = 0
        for p in parts:
            for k in TRANSITION_FIELDS:
                v = p.columns[k]
                cols[k].append(v + offset if k == "episode_id" else v)
            for e in p.episodes:
                e2 = EpisodeRecord(**{**asdict(e), "episode_id": e.episode_id + offset})
                eps.append(e2)
            offset += int(p.columns["episode_id"].max()) + 1 if len(p) else 0
        return DemoDataset(
            {k: np.concatenate(v) for k, v in cols.items()}, eps, parts[0].metadata
        )

    # ------------------------------------------------------------------- stats
    def stats(self) -> dict:
        """The section 29 Phase 1 validation report."""
        eps = self.episodes
        lens = np.array([e.length for e in eps]) if eps else np.zeros(0)
        n_ep = len(eps)
        out = {
            "n_episodes": n_ep,
            "n_transitions": len(self),
            "success_fraction": float(np.mean([e.success for e in eps])) if n_ep else 0.0,
            "violating_episode_fraction": (
                float(np.mean([e.total_cost > 0 for e in eps])) if n_ep else 0.0
            ),
            "violating_step_fraction": (
                float(self.columns["violation"].mean()) if len(self) else 0.0
            ),
            "unavoidable_episode_fraction": (
                float(np.mean([e.unavoidable for e in eps])) if n_ep else 0.0
            ),
            "mean_cost_per_episode": float(np.mean([e.total_cost for e in eps])) if n_ep else 0.0,
            "label_counts": {
                lab: int(sum(e.label == lab for e in eps)) for lab in sorted({e.label for e in eps})
            },
            "length": {
                "mean": float(lens.mean()) if n_ep else 0.0,
                "median": float(np.median(lens)) if n_ep else 0.0,
                "min": int(lens.min()) if n_ep else 0,
                "max": int(lens.max()) if n_ep else 0,
            },
            "obs_dim": int(self.columns["obs"].shape[1]) if len(self) else 0,
            "act_dim": int(self.columns["action"].shape[1]) if len(self) else 0,
        }
        # WALL CLEARANCE. `wall_sd` is the signed distance from the ball CENTRE to the
        # nearest wall box, so contact is at the ball radius, not at zero -- the same
        # 0.11 threshold `scripts/eval_sr.py` uses for its geometric collision proxy
        # (ball radius ~0.095 plus a hair). Reported here because a demonstration set
        # is only usable as an expert if it is collision-free, and because the
        # DISTRIBUTION is what decides whether BC ever sees a near-wall state at all:
        # week 3 measured that a clearance-aware planner produces datasets with ZERO
        # near-wall coverage, which caps what BC can learn about recovering from one.
        if len(self):
            w = self.columns["wall_sd"]
            w = w[np.isfinite(w)]
            if w.size:
                per_ep_min = []
                ep_col = self.columns["episode_id"]
                wall_all = self.columns["wall_sd"]
                for e in eps:
                    m = wall_all[ep_col == e.episode_id]
                    m = m[np.isfinite(m)]
                    if m.size:
                        per_ep_min.append(float(m.min()))
                pem = np.array(per_ep_min) if per_ep_min else np.zeros(0)
                out["wall_clearance"] = {
                    "mean_step": float(w.mean()),
                    "median_step": float(np.median(w)),
                    "min_step": float(w.min()),
                    "mean_episode_min": float(pem.mean()) if pem.size else 0.0,
                    "min_episode_min": float(pem.min()) if pem.size else 0.0,
                    "p05_step": float(np.percentile(w, 5)),
                    # The expert-validity numbers. BALL_CONTACT = 0.11 in eval_sr.py.
                    "collision_step_fraction": float((w <= 0.11).mean()),
                    "collision_episode_fraction": (
                        float((pem <= 0.11).mean()) if pem.size else 0.0
                    ),
                    # "does BC ever see a state near a wall?"
                    "frac_steps_below_0.20": float((w <= 0.20).mean()),
                }
        if len(self):
            sd = self.columns["constraint_sd"]
            finite = sd[np.isfinite(sd)]
            if finite.size:
                out["constraint_sd"] = {
                    "median": float(np.median(finite)),
                    "frac_inside": float((finite <= 0).mean()),
                }
        return out

    # --------------------------------------------------------------------- io
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            schema_version=np.array(SCHEMA_VERSION),
            episodes=np.array(json.dumps([asdict(e) for e in self.episodes])),
            metadata=np.array(json.dumps(asdict(self.metadata))),
            **self.columns,
        )
        # A sidecar so the stats are readable without loading the arrays.
        Path(str(path).replace(".npz", "") + "_metadata.json").write_text(
            json.dumps({"metadata": asdict(self.metadata), "stats": self.stats()}, indent=2)
        )
        return path

    @staticmethod
    def load(path: str | Path) -> "DemoDataset":
        z = np.load(Path(path), allow_pickle=False)
        ver = int(z["schema_version"])
        if ver != SCHEMA_VERSION:
            raise ValueError(
                f"dataset schema version {ver}, this code writes {SCHEMA_VERSION}; "
                f"refusing to guess how the columns moved"
            )
        eps = [EpisodeRecord(**d) for d in json.loads(str(z["episodes"]))]
        # Filter to declared fields: a dataset written by an older revision lacks
        # `env_kwargs`, and one written by a newer revision may carry a key this
        # code does not know. Neither should be a crash -- the schema version is
        # what guards the COLUMNS, which is where a silent mismatch would matter.
        known = {f.name for f in fields(DatasetMetadata)}
        raw_meta = json.loads(str(z["metadata"]))
        meta = DatasetMetadata(**{k: v for k, v in raw_meta.items() if k in known})
        return DemoDataset({k: z[k] for k in TRANSITION_FIELDS}, eps, meta)
