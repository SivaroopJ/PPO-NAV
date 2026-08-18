#!/usr/bin/env python
"""Generate Stage 1b Phase B configs: the four non-binary penalty shapes.

Phase A sweeps penalty MAGNITUDE with a binary indicator. Phase B holds the
winning magnitude and varies HOW the penalty is charged, which is the axis that
addresses the measured pathology directly -- a binary penalty is piecewise
constant, so it carries no gradient about how close the agent is, and the
variance-minimising response is maximum margin, i.e. hugging the opposite wall.

    python scripts/make_shape_configs.py --penalty -0.05
"""
from __future__ import annotations

import argparse
import pathlib

HDR = """# STAGE 1b PHASE B of MD_files/week2/PLAN_PENALTY_SHAPE.md -- penalty SHAPE.
#
# One thing changes against Phase A's best magnitude: `cconstraint.shape`.
# Geometry (the wedge moat), penalty magnitude and goal_reward are all held.
#
# WHY SHAPE IS A SEPARATE AXIS FROM MAGNITUDE
# `binary` charges `penalty` inside the region and 0 outside: piecewise constant,
# so the derivative of expected penalty w.r.t. position is zero everywhere except
# a delta at the boundary. The agent can learn THAT the region is bad but never
# HOW CLOSE it is. Every positive margin looks identical in the value function,
# and among equally-valued options a Gaussian policy with std ~0.27 minimises
# variance by taking the largest margin available.
#
# That is exactly what Stage 1 measured: median distance to the nearest wall fell
# 0.315 -> 0.103 and steps-within-0.15-of-a-wall rose 16.9%% -> 90.9%%. The agent
# swapped one wall for the other rather than keeping a sensible clearance.
#
# COST IS THE SAME YARDSTICK IN EVERY ARM
# `info["cost"]` stays the binary indicator whatever the shape. The shape is only
# the training device; cost is what is measured. Folding shape into cost would
# grade each arm on its own scale and make the comparison meaningless.
#
{note}"""

NOTES = {
    "linear_depth": """# `linear_depth`: penalty scales with PENETRATION DEPTH, zero at the boundary.
# It shares `binary`'s optimum -- both vanish outside the region -- so the two
# differ ONLY in learnability. This is the cleanest test of the gradient
# hypothesis, because a difference here cannot be attributed to a different MDP.""",
    "margin_ramp": """# `margin_ramp`: a warning band OUTSIDE the region, ramping to full penalty at
# the edge. The agent pays before it is illegal, so it has gradient while still
# legal. NOTE this CHANGES THE OPTIMAL POLICY -- it is not potential-based
# shaping and carries no Ng-Harada-Russell invariance; it defines a different MDP
# whose optimum keeps a standoff. Report it as such. The failure mode to watch
# for is the ramp acting as a hard wall, which the clearance profile detects as a
# standoff far exceeding `margin`.""",
    "inverse_dist": """# `inverse_dist`: penalty * exp(-d/sigma), smooth everywhere and never exactly
# zero, so there is signal at every point in the maze. Also changes the optimal
# policy -- same caveat as margin_ramp.""",
    "cost_only": """# `cost_only`: the reward is left completely untouched; cost is still logged.
# This is the PPO-Lagrangian baseline and the control that shows what the reward
# penalty is actually buying. Expect it to reproduce Stage 0 (success ~1.000)
# while paying the full unconstrained cost of ~15.8 -- if it does not, something
# other than the penalty is influencing behaviour.""",
}

EXTRA = {"margin_ramp": "  margin: 0.25\n", "inverse_dist": "  sigma: 0.20\n"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--penalty", type=float, required=True)
    ap.add_argument("--base", default="configs/pointmaze_c_wedge.yaml")
    a = ap.parse_args()

    body = pathlib.Path(a.base).read_text().split("exp_name:", 1)[1].split("\n", 1)[1]
    for shape, note in NOTES.items():
        out = HDR.format(note=note.rstrip("\n") + "\n") + f"exp_name: ppo_pms_{shape}\n" + body.replace(
            "  penalty: -1.0\n", f"  penalty: {a.penalty}\n"
        ).replace("  goal_reward: 1.0\n", f"  shape: {shape}\n{EXTRA.get(shape,'')}  goal_reward: 1.0\n")
        assert f"shape: {shape}" in out and f"penalty: {a.penalty}" in out
        # exp_name MUST start its own line. It once got concatenated onto the
        # last comment line, so YAML never saw it, every config fell back to the
        # default exp_name "ppo", and run dirs -- named
        # {env}__{exp_name}__{seed}__{unix_ts} -- COLLIDED ACROSS CONFIGS when
        # the sweep launched them in the same second. 12 runs landed in 8
        # directories and each mixed one run's config.yaml with another's
        # model.pt. Silent, and it cost 46 minutes of compute.
        assert f"\nexp_name: ppo_pms_{shape}\n" in out, "exp_name is not on its own line"
        p = pathlib.Path(f"configs/pointmaze_s_{shape}.yaml")
        p.write_text(out)
        print(f"{p}  shape={shape} penalty={a.penalty}")


if __name__ == "__main__":
    main()
