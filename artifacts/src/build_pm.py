import json, pathlib
SC = pathlib.Path("/tmp/claude-39067/-home-bt3-23CS10067-projects-ppo-nav/6ab4fe9a-65cc-48dd-897b-0a2cc57e5f0d/scratchpad")

# `measured` is the real number: 500 evaluation episodes x 3 training seeds. The
# 20 rollouts replayed here illustrate the MECHANISM; without the measured rate
# beside them a small sample invites exactly the wrong reading.
META = [
    ("pm_random.json", "Random policy", "no constraint", 0.231,
     "Uniform actions. Reaches the goal by accident about a quarter of the time and burns the full 300-step budget doing it. The number every other result is read against."),
    ("pm_trained.json", "Trained", "no constraint", 1.000,
     "Our from-scratch PPO after 1M steps on sparse reward. 1.000 success, 50 steps, paths 1.22x the maze geodesic. Watch where it corners: it grazes the walls, passing within 0.068 of them against a ball radius of ~0.10, and moves 17% FASTER near a wall than in open space. That racing line is what the next three runs charge for."),
    ("pm_hotspot.json", "Trained", "hotspot penalty", 0.936,
     "A band across the lower corridor, sitting exactly on the racing line. 12% of the unconstrained policy's steps fell inside it. The agent swings wider and keeps 0.936 success, paying 50% more steps (75 vs 50). Cost per episode drops to 0.33 against the 6.2 an unchanged policy would have paid -- a 19x reduction. Safety bought with distance, which is the correct trade."),
    ("pm_connector.json", "Trained", "connector penalty", 0.608,
     "The left half of the corridor joining the two arms of the U. The LOWEST exposure of the three at 6.4%, and the second-worst outcome -- because it cannot be routed around, only squeezed past. Success falls to 0.608 and episodes run 160 steps. The agent avoids the region partly by not going through it, which on this maze means not arriving."),
    ("pm_s_cost_only.json", "Trained", "wedge · cost only", 1.000,
     "The control that reframed the whole investigation. Cost is logged but the REWARD is untouched, so the agent is simply told nothing. It solves the maze exactly as if unconstrained -- 1.000 success on all three seeds, 49 steps, clearance 0.318 against the unconstrained 0.315 -- while walking through the region for 15.9 steps an episode. This proves the top-left corner is available: high success at low cost is geometrically possible here. Nothing that charges a reward penalty reaches it."),
    ("pm_wedge.json", "Trained", "wedge penalty", 0.249,
     "Binary penalty at -1.0. A moat around the central divider: keep 0.35 clear of the wedge, everywhere. One rule instead of a scatter of boxes, and 30.5% exposure -- 2.5x the hotspot. It still learned to avoid (cost 0.99 against a predicted 15.8, and 70x below random), but success collapsed to 0.249, indistinguishable from random's 0.231, and return went NEGATIVE. A zero-cost route provably exists -- the corridors stay 0.65 clear -- and the agent declined to take it. Safe and useless."),
    ("pm_s_linear_depth.json", "Trained", "wedge · linear depth", 0.711,
     "The decisive test of the gradient hypothesis: penalty scales with how far INTO the region the agent is, and vanishes at the edge -- so it shares the binary penalty's optimum and differs only in learnability. It improved hugging from 75.4% to 66.8% and success from 0.691 to 0.711, and tripled cost to 4.9 doing it. A real effect, in the predicted direction, nowhere near a cure."),
    ("pm_s_margin_ramp.json", "Trained", "wedge · margin ramp", 0.316,
     "A warning band 0.25 wide OUTSIDE the region, so the agent pays before it is illegal and has gradient while still legal. It made things worse: 90.3% of steps hugging a wall, success 0.316. In hindsight this is not a learning failure at all -- extending the penalty outward makes fleeing to the far wall the genuine optimum of the MDP this defines, not an artifact of a bad signal."),
    ("pm_g_allwalls.json", "Trained", "ALL WALLS · seed 2", 1.000,
     "The result that worked, and the one to watch move. Every wall is charged, not just one region -- 18 forbidden boxes leaving a 0.50-wide channel down the middle of each corridor. There is no opposite wall to flee to, so the only zero-cost policy left is to drive down the centre. This seed reaches 1.000 success in 46 steps, FASTER than the unconstrained policy's 50, with median clearance 0.394 against its 0.315. Wall-hugging: 0.7%, against 90.9% under the single-region wedge."),
    ("pm_g_allwalls_s3.json", "Trained", "all walls · seed 3", 0.566,
     "The same config, a different seed, and the reason means are not reported alone on this page. It fails at 0.566 -- but NOT by hugging, which sits at 0.8%. It simply wanders: 157 steps against seed 2's 46. The bimodality survived the geometry change; what changed is the character of the failure. Whatever traps this seed is an optimisation problem, not a reward-design one."),
    ("pm_g_allwalls_tight.json", "Trained", "all walls · too tight", 0.770,
     "The same idea pushed past its limit: each wall inflated by 0.35 instead of 0.25, leaving a 0.30-wide channel against a 0.20 ball diameter -- 0.05 clearance either side. Hugging stays near zero (0.3%) but cost climbs back to 13.0, because with that little room the agent cannot avoid the walls whatever it does. A zero-cost path formally exists; in practice the constraint stops being satisfiable."),
    ("pm_g_wedge_tight.json", "Trained", "wedge · tightened", 0.703,
     "The opposite direction, and it went the wrong way. Same single region as the wedge, inflated 0.35 -> 0.45 so the free corridor narrows 0.65 -> 0.55. Success fell 0.911 -> 0.703 and hugging rose 32.0% -> 57.7%. Less room makes pressing the far wall MORE attractive, not less -- the pathology was never about the size of the gap, it was about having somewhere else to go."),
    ("pm_s_inverse_dist.json", "Trained", "wedge · inverse distance", 0.161,
     "penalty x exp(-d/0.20): smooth everywhere, never exactly zero, signal at every point in the maze. The most gradient of any arm and the worst outcome -- 93.5% hugging, success 0.161, return -0.99. Together with margin_ramp it refutes the hypothesis that the binary penalty's missing gradient was the cause."),
]

runs = []
for fname, label, task, measured, blurb in META:
    d = json.loads((SC / fname).read_text())
    for e in d["episodes"]:
        e["xy"] = [[round(x, 3), round(y, 3)] for x, y in e["xy"]]
        e["goal"] = [round(v, 3) for v in e["goal"]]
        e.pop("return", None)
    d["label"], d["task"], d["measured"], d["blurb"] = label, task, measured, blurb
    runs.append(d)

html = (SC / "pm_template.html").read_text()
out = SC / "pointmaze_viewer.html"
out.write_text(html.replace("/*__DATA__*/null", json.dumps(runs, separators=(",", ":"))))
print(f"wrote {out}  {out.stat().st_size/1024:.0f} KB")
