"""PPO-Lagrangian: a SEPARATE algorithm, not a modification of `ppo/`.

Week 3 continuation, Architecture B. The vanilla PPO in `ppo/` is an
experimental baseline and must stay reproducible, so nothing here edits it. This
package IMPORTS `ppo.core.ActorCritic`, `ppo.buffer.RolloutBuffer` and
`ppo.utils` and adds three things on top:

    * a COST critic (separate network, fresh init -- BC contains no information
      about constraint value, so pretending otherwise would be dishonest),
    * a second GAE pass over the cost signal, using the SAME tested
      `compute_gae`,
    * a Lagrange multiplier lambda >= 0 driven by the measured episodic cost
      against a budget.

`git diff ppo/` is unaffected by anything in this package.
"""

from ppo_lag.core import LagrangianActorCritic  # noqa: F401
from ppo_lag.config import LagArgs  # noqa: F401
