"""PPO + Sibling Rivalry (Trott et al., NeurIPS 2019).

This is a SEPARATE algorithm, not a modification of `ppo/`. Nothing here edits,
subclasses or monkey-patches anything under `ppo/`; the PPO update is a verbatim copy and
`ppo.core.ActorCritic`, `ppo.buffer.compute_gae`, `ppo.utils.make_env` and
`ppo.utils.Logger` are reused unchanged. `git diff ppo/` must stay empty, and
`tests/test_ppo_sr.py` asserts it.

    python -m ppo_sr.train --config configs/ppo_sr/sr_hard_sr.yaml --seed 1

See `PPO_SR.md` for the brief, `docs/ppo_sr_implementation.md` for what is reproduced
from the paper versus adapted, and `docs/ppo_sr_results.md` for the measurements.
"""

from ppo_sr.config import SRArgs, SRConfig, parse_sr_args
from ppo_sr.core import SRActorCritic
from ppo_sr.rewards import REWARD_MODES, GeodesicDistance, episode_reward

__all__ = [
    "SRArgs",
    "SRConfig",
    "parse_sr_args",
    "SRActorCritic",
    "REWARD_MODES",
    "GeodesicDistance",
    "episode_reward",
]
