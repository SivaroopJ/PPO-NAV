#!/usr/bin/env python
"""Inline the matched rollout JSON into sr_template.html -> artifacts/sr_bc_viewer.html.

Same arrangement as build_pm.py: a template with a `/*__DATA__*/null` placeholder and a
build step that substitutes the data, so the page stays self-contained (no server, no
network) and the data cannot drift from the template's expectations.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def main() -> None:
    tpl = (HERE / "sr_template.html").read_text()
    data = {}
    # TRACK A: the 8-d observation, two hand-built mazes.
    for m in ("medium", "hard"):
        p = HERE / f"sr_{m}.json"
        if p.exists():
            d = json.loads(p.read_text())
            d["track"] = "A"
            d["obs_dim"] = 8
            data[f"A · {m}"] = d
    # TRACK B: the 24-d observation, UNSEEN maps from the generated bank. Kept in the
    # same page but under distinct keys, because a viewer that let you flip between them
    # without saying which observation you were looking at would invite exactly the
    # cross-track comparison the whole design forbids.
    p = HERE / "obs_bank.json"
    if p.exists():
        for name, d in json.loads(p.read_text()).items():
            d["track"] = "B"
            d["obs_dim"] = 24
            data[f"B · {name}"] = d
    if not data:
        raise SystemExit("no rollout JSON found; run scripts/rollout_sr.py / rollout_bank.py")
    out = ROOT / "artifacts" / "sr_bc_viewer.html"
    out.write_text(tpl.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":"))))
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
