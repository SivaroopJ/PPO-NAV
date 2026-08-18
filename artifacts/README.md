# Published artifacts — local copies

The four pages below are **self-contained HTML**: no external requests except
Google Fonts, all data inlined. Open any of them directly in a browser from a
checkout — no server, no build step, no network needed for the content itself.

They are kept here because the live URLs are hosted by an external service whose
retention this repository does not control, and `MD_files/week2/WEEK2_REPORT.md`
links to all four. If a link ever dies, the page itself is still here and can be
reopened locally or republished.

| file | live URL | what it shows |
|---|---|---|
| `pointmaze_viewer.html` | [cce0b07d](https://claude.ai/code/artifact/cce0b07d-9b81-4775-84e0-b2003f4a35d7) | 13 policies, animated replay with play/scrub, forbidden regions drawn |
| `phaseA.html` | [e2e60ac0](https://claude.ai/code/artifact/e2e60ac0-111e-4e98-b170-aba9d193ece6) | Stage 1b Phase A — penalty magnitude across a 50x range |
| `phaseB.html` | [a5dff07a](https://claude.ai/code/artifact/a5dff07a-27a7-4c2d-944e-0290b57222cf) | Stage 1b Phase B — five penalty shapes, and the trade curve |
| `geometry.html` | [a3c807e9](https://claude.ai/code/artifact/a3c807e9-d4ee-4c3c-9228-0172831c052b) | constraint geometry — the all-walls result |

## Regenerating

`src/` holds the templates, build scripts and the rollout JSON each page inlines.
A build script substitutes its data into the `/*__DATA__*/null` placeholder in the
matching template:

```bash
python src/build_pm.py          # pm_template.html   + pm_*.json  -> pointmaze_viewer.html
# phaseB.html and geometry.html: substitute phaseB_data.json / geom_data.json
# into phaseB_tpl.html / geom_tpl.html at the same placeholder.
```

Paths inside the build scripts point at the scratchpad directory they were written
in and need updating to `artifacts/src/` before rerunning.

The rollout JSON is produced by `scripts/rollout_pointmaze.py`, which reads the
forbidden geometry from the **checkpoint's own** `cconstraint` rather than from a
literal, so a regenerated page cannot disagree with the task its policy trained on:

```bash
python scripts/rollout_pointmaze.py \
    --checkpoint runs/PointMaze_UMaze-v3__ppo_pmg_allwalls__2__*/model.pt \
    --episodes 20 --out artifacts/src/pm_g_allwalls.json --label "all walls"
```

## A caveat on what these show

Trajectory replays are **20 rollouts from a single seed**. Every success rate
quoted on the pages is the measured figure — 500 evaluation episodes x 3 training
seeds — and the two can disagree, deliberately. The outcome distribution on these
configs is **bimodal**, so a replay drawn from a good seed will look better than
the mean, and one drawn from a bad seed worse. The number is the thing to trust;
the picture is there to show the mechanism.
