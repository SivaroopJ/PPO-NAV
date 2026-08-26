"""Behavioural cloning: demonstration data, BC training, and BC->PPO handoff.

Deliberately a SEPARATE package from `ppo/`. Week 3's central restriction is that
the PPO algorithm does not change; keeping every BC artifact out of `ppo/` makes
that auditable with `git diff ppo/` rather than by reading diffs line by line.
"""

from bc.dataset import DemoDataset, EpisodeRecord, TRANSITION_FIELDS  # noqa: F401
