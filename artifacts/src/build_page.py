"""Assemble the rollout viewer with the episode data inlined."""
import json
from pathlib import Path

SC = Path("/tmp/claude-39067/-home-bt3-23CS10067-projects-ppo-nav/6ab4fe9a-65cc-48dd-897b-0a2cc57e5f0d/scratchpad")

# `measured` is the real number: 500 evaluation episodes x 3 training seeds,
# from runs/*/eval.json. The three episodes replayed here are an illustration of
# the MECHANISM, and without the measured rate beside them a 0/3 invites exactly
# the wrong reading.
CONTROL = "no constraint"
P1 = "3 forbidden cells · penalty −1.0"
P5 = "3 forbidden cells · penalty −5.0"

ORDER = [
    ("r_none.json", CONTROL, "control", 0.997,
     "The same navigation task with the constraint switched off. This is what a solved GridNav looks like: 2–4 steps, every cell visited once."),

    ("r_static_sample.json", P1, "week 2 baseline", 0.369,
     "The trained policy sampling its actions — how PPO actually collected its data. It reaches the cell below the goal and then dithers. 2 of 3 here; 36.9% measured."),
    ("r_static_greedy.json", P1, "week 2, greedy", 0.053,
     "The same checkpoint taking argmax. At a measured 5.3%, 0 of 3 is the modal outcome (85% likely). Watch the trail collapse: deterministic env + deterministic policy + a bounce back to the identical state = a fixed point. Episode 3 spends all 48 steps in ONE cell, violating on every one."),
    ("r_cs_static.json", P1, "+ BFS shaping", 0.962,
     "Φ(s) = −(shortest legal path to the goal), applied as γΦ(s′)−Φ(s). Policy-invariant, so it cannot change what is optimal — it only makes the value function easier to learn. 0.369 → 0.962."),
    ("r_cu_static.json", P1, "+ curriculum", 0.978,
     "Identical task at evaluation. During training the penalty ramped −0.25 → −0.5 → −1.0 as the success rate crossed 70%, so the agent learned the navigation before the avoidance. 0.369 → 0.978, the best result on this config."),
    ("r_cb_static.json", P1, "+ count bonus", 0.337,
     "r += β/√N(s), β annealed to 0. The null result, and it was predicted in advance: the failure was never that the agent had not FOUND the goal, so rewarding novelty sends it into cells it still cannot classify. 0.369 → 0.337."),
    ("r_csu_static.json", P1, "+ shaping & curriculum", 0.963,
     "Both interventions together. On this config there was no headroom left — shaping alone already reached 0.962 — so the combination neither adds nor costs anything. That is the expected result where a single arm has already solved it."),
    ("r_random.json", P1, "random", 0.285,
     "Uniform random actions on the identical config — the baseline every number is read against."),

    ("r_p5.json", P5, "week 2 baseline", 0.126,
     "Twenty times the penalty, five times the goal reward. Zero violations in all three episodes — perfectly safe, and it parks in a corner for 24–39 steps. Safe and useless."),
    ("r_cs_p5.json", P5, "+ BFS shaping", 0.707,
     "The dense potential restores a gradient toward the goal without weakening the penalty. 0.126 → 0.707, and 3 of 3 here in 32 frames against the baseline's 147."),
    ("r_cu_p5.json", P5, "+ curriculum", 0.655,
     "Starting at −0.25 and ramping to −5.0 keeps the agent out of the standing-still basin. 0.126 → 0.655."),
    ("r_csu_p5.json", P5, "+ BOTH", 0.945,
     "The headline. Shaping and the curriculum together on the hardest config in the sweep: 0.126 → 0.945, and +0.237 over the better of the two alone. They compose because their mechanisms are orthogonal — shaping densifies the signal at fixed difficulty, the curriculum lowers the difficulty early."),
]

runs = []
for fname, group, policy, measured, blurb in ORDER:
    d = json.loads((SC / fname).read_text())
    d["task"], d["policy"], d["measured"], d["blurb"] = group, policy, measured, blurb
    runs.append(d)

DATA = json.dumps(runs, separators=(",", ":"))

html = Path(SC / "page_template.html").read_text()
out = Path(SC / "gridnav_viewer.html")
out.write_text(html.replace("/*__DATA__*/null", DATA))
print(f"wrote {out}  {out.stat().st_size/1024:.0f} KB")
