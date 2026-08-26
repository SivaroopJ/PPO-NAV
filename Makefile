# ppo-nav — all targets inherit the thread pin and the CUDA lockout below.
#
# Why the env vars and not just torch.set_num_threads(): OpenMP reads
# OMP_NUM_THREADS at torch IMPORT time, so setting it in Python is already too
# late for the OpenMP pool. This is a shared 16-core box; 2 threads is measured
# to be the right pin (a 50->64->64->4 MLP at batch 1024 is 0.34s/200 updates,
# env stepping dominates anyway).
#
# CUDA_VISIBLE_DEVICES="" does double duty: silences the "driver too old"
# warning on every process, and guarantees we never grab the shared K80.

PY      ?= $(CURDIR)/.venv/bin/python
THREADS ?= 2
NICE    ?= nice -n 10
DEMO_EPISODES ?= 100
BC_EPOCHS ?= 1500
BC_EPOCHS_B ?= 400
SEEDS   ?= 1 2 3

export OMP_NUM_THREADS      = $(THREADS)
export MKL_NUM_THREADS      = $(THREADS)
export OPENBLAS_NUM_THREADS = $(THREADS)
export NUMEXPR_NUM_THREADS  = $(THREADS)
export CUDA_VISIBLE_DEVICES =
export PYTHONHASHSEED       = 0

.PHONY: help setup test test-env test-ppo ref ref-fast check-ref cartpole gridnav sb3 baseline plot plot-sb3 record sheet watch tb clean \
        reeval-constraints sweep-cs sweep-cb sweep-cu sweep-csu sweep-ct baseline-static eval-static summarize-static \
        test-sr sr-calibrate sweep-sr sweep-sr-abl eval-sr figures-sr summarize-sr

help: ## show this help
	@grep -hE '^[a-z][a-z0-9-]*:.*?##' $(MAKEFILE_LIST) | sed -e 's/:.*##/\t/' | expand -t22

setup: ## editable install into the external venv (the one mutating step)
	uv pip install --python $(PY) -e ".[dev,video]"

test-env: ## env + vector-API tests (must be green today)
	$(PY) -m pytest tests/ -q -m "not needs_ppo"

test-ppo: ## tests for the PPO you are writing (red until implemented)
	$(PY) -m pytest tests/ -q -m needs_ppo

test: ## everything
	$(PY) -m pytest -q

ref: ## known-good cleanrl baseline on CartPole — the gate's yardstick (~4 min)
	$(NICE) $(PY) reference/ppo_cleanrl_ref.py --seed 1 --total-timesteps 500000 --no-cuda

ref-fast: ## same, 150k steps — for quick iteration, does NOT reach 500
	$(NICE) $(PY) reference/ppo_cleanrl_ref.py --seed 1 --total-timesteps 150000 --no-cuda

check-ref: ## assert the reference run logged episodic_return AND solved the task
	$(PY) scripts/check_run.py --pattern 'runs/CartPole-v1__ppo_cleanrl_ref__*' --require charts/episodic_return --min-last 450

cartpole: ## YOUR PPO on CartPole, 3 seeds — PLAN.md's hard gate
	@for s in $(SEEDS); do $(NICE) $(PY) -m ppo.train --config configs/cartpole.yaml --seed $$s || exit 1; done

gridnav: ## YOUR PPO on GridNav-v0, 3 seeds
	@for s in $(SEEDS); do $(NICE) $(PY) -m ppo.train --config configs/gridnav_v0.yaml --seed $$s || exit 1; done

sb3: ## SB3 oracle on GridNav-v0, 3 seeds
	@for s in $(SEEDS); do $(NICE) $(PY) scripts/train_sb3.py --config configs/gridnav_v0.yaml --seed $$s || exit 1; done

pendulum: ## STAGE A gate for continuous actions — 3 seeds, ~30 min in parallel
	@for s in $(SEEDS); do $(NICE) $(PY) -m ppo.train --config configs/pendulum.yaml --seed $$s || exit 1; done

pointmaze: ## YOUR PPO on PointMaze UMaze (dense), 3 seeds
	@for s in $(SEEDS); do $(NICE) $(PY) -m ppo.train --config configs/pointmaze.yaml --seed $$s || exit 1; done

sb3-pointmaze: ## SB3 oracle on PointMaze, same config, 3 seeds
	@for s in $(SEEDS); do $(NICE) $(PY) scripts/train_sb3.py --config configs/pointmaze.yaml --seed $$s || exit 1; done

baseline-pointmaze: ## random-policy reference on PointMaze
	$(PY) scripts/eval.py --policy random --env-id PointMaze_UMazeDense-v3 \
	    --env-kwargs continuing_task False --episodes 200 --seed 0 \
	    --out-json runs/pointmaze_random_baseline.json

plot-pointmaze: ## ours vs SB3 vs random on PointMaze
	$(PY) scripts/plot_curves.py \
	    --runs 'runs/PointMaze*__ppo_pointmaze__*' 'runs/sb3__PointMaze*' \
	    --labels 'ours (PPO)' 'SB3 PPO (oracle)' \
	    --baseline-json runs/pointmaze_random_baseline.json \
	    --title 'PointMaze UMaze (dense) — episodic return' \
	    --out figures/pointmaze_ppo_vs_sb3.png

# MuJoCo rendering needs a GL backend, and EGL here needs the GPUs VISIBLE -- test-sr-bc demos-sr diversity-sr bc-sr sweep-sr-bc eval-sr-bc \
	eval-bc-only cases-sr-bc viewer-sr summarize-sr-bc track-a test-lidar mazes-b configs-b demos-b bc-b sweep-b eval-b track-b figures-b viewer-b
# so these two targets deliberately undo the Makefile-wide CUDA lockout. They
# render only; no tensor op ever touches the GPU. See GPU_NOTES.md.
record-pointmaze: ## mp4 of the trained PointMaze policy.  make record-pointmaze CKPT='runs/PointMaze*ppo_pointmaze*1*/model.pt'
	CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl $(PY) scripts/record.py --checkpoint '$(CKPT)' \
	    --mode video --episodes 3 --out videos/pointmaze_ppo

sheet-pointmaze: ## contact sheet of the trained PointMaze policy
	CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl $(PY) scripts/record.py --checkpoint '$(CKPT)' \
	    --mode contact-sheet --episodes 2 --stride 6 --max-frames 18 \
	    --out figures/pointmaze_rollout

baseline: ## random-policy reference number
	$(PY) scripts/eval.py --policy random --env-id GridNav-v0 --episodes 2000 --seed 0 --out-json runs/random_baseline.json

# --- week 2: soft constraints (PLAN_Week2.md section 4) ----------------------
# The GPU is not an option here (sm_37 K80s against an sm_75+ torch build, and
# the tensor math is ~9% of wall clock anyway), so throughput comes from running
# JOBS training processes side by side at the same 2-thread pin.

JOBS ?= 7

sweep-constraints: ## all 19 constraint configs x 3 seeds, 7-wide (~2h)
	$(PY) scripts/sweep.py --configs 'configs/gridnav_c_*.yaml' --seeds $(SEEDS) --jobs $(JOBS) --skip-existing

sweep-constraints-sb3: ## SB3 oracle on three representative constraint configs
	$(PY) scripts/sweep.py --trainer sb3 --jobs $(JOBS) --seeds $(SEEDS) \
	    --configs configs/gridnav_c_static.yaml configs/gridnav_c_lock_ep.yaml configs/gridnav_c_moving_k2.yaml

baseline-constraints: ## random baseline for EVERY constraint config (each needs its own)
	@for c in configs/gridnav_c_*.yaml; do \
	    n=$$(basename $$c .yaml); \
	    echo "== $$n"; \
	    $(PY) scripts/eval.py --policy random --config-env $$c --episodes 2000 --seed 0 \
	        --out-json runs/random_$$n.json --quiet || exit 1; \
	done

eval-constraints: ## greedy AND sampling eval of every constraint run
	$(PY) scripts/eval_sweep.py --runs 'runs/GridNav-v0__ppo_c_*' --episodes 500 --seed 0

summarize-constraints: ## the cross-config table -> RESULTS_CONSTRAINTS.md
	$(PY) scripts/summarize_sweep.py --runs 'runs/GridNav-v0__ppo_c_*' --group \
	    --title 'Week 2, task 1: soft constraints on GridNav 8x8' \
	    --out MD_files/week2/RESULTS_CONSTRAINTS_table.md --csv runs/constraints_summary.csv

# --- static soft constraints, full observability (PLAN_MASTER_WEEK2.md) ------
# The live objective: lift the NON-TEMPORAL constraint family while the
# observation stays the full 8x8 grid -- 192 inputs, byte for byte the encoding
# week 2 used. No window, no cropping, no hand-computed features.
#
# Three arms, each changing exactly ONE thing against gridnav_c_<name>.yaml, so
# their effects stay attributable:
#   cs = BFS potential shaping         (Stage 2a)   family mean 0.414 -> 0.915
#   cb = count-based exploration bonus (Stage 3)    0.414 -> 0.391, a null
#   cu = success-triggered curriculum  (Stage 4)    0.414 -> 0.853
# then ONE combination, run only after the singles were measured:
#   csu = cs + cu, no count bonus (it measured as a null and a regression on
#         static_nobt, so folding it in would add noise and nothing else)
# Nine configs each: the 8 static-family configs plus a control. Compare against
# the existing runs/GridNav-v0__ppo_c_* -- those are NOT retrained.
#
# `csu` has no `none` control: the curriculum ramps a constraint knob, and
# kind: none has no constraint to ramp (ppo/config.py rejects it). The
# do-no-harm check for shaping on an unconstrained task is cs_none.
#
# `reeval-constraints` comes first and needs no training: Stage 0 fixed the
# optimality oracle that everything else is judged by.
#
# ct_* (Stage 2b, the time-indexed potential) targets the TEMPORAL families and
# is out of scope here; its target is kept because the configs are valid.

reeval-constraints: ## Stage 0: re-evaluate the 19 week-2 configs with the BFS oracle
	$(PY) scripts/eval_sweep.py --runs 'runs/GridNav-v0__ppo_c_*' --episodes 500 --seed 0

sweep-cs: ## Stage 2a: BFS potential shaping, 9 configs x 3 seeds (~50 min)
	$(PY) scripts/sweep.py --configs 'configs/gridnav_cs_*.yaml' --seeds $(SEEDS) --jobs $(JOBS) --skip-existing

sweep-cb: ## Stage 3: count bonus, 9 configs x 3 seeds (~50 min)
	$(PY) scripts/sweep.py --configs 'configs/gridnav_cb_*.yaml' --seeds $(SEEDS) --jobs $(JOBS) --skip-existing

sweep-cu: ## Stage 4: success-triggered curriculum, 9 configs x 3 seeds (~50 min)
	$(PY) scripts/sweep.py --configs 'configs/gridnav_cu_*.yaml' --seeds $(SEEDS) --jobs $(JOBS) --skip-existing

sweep-csu: ## Stages 2a+4 COMBINED: shaping + curriculum, 9 configs x 3 seeds (~50 min)
	$(PY) scripts/sweep.py --configs 'configs/gridnav_csu_*.yaml' --seeds $(SEEDS) --jobs $(JOBS) --skip-existing

# ---------------------------------------------------------------- PPO + Sibling Rivalry
# Trott et al., NeurIPS 2019. See PPO_SR.md, docs/ppo_sr_implementation.md.
# `ppo/` is NOT modified: ppo_sr/ is a separate package, like ppo_lag/.

test-sr: ## the Sibling Rivalry spec (fast tests only)
	$(PY) -m pytest tests/test_ppo_sr.py -q -m "not slow"

sr-calibrate: ## measure the sibling separation rho, which is how sr.epsilon is chosen
	@for m in easy medium hard; do $(PY) scripts/sr_calibrate.py --maze $$m --pairs 64 || exit 1; done

sweep-sr: ## the full grid: 3 mazes x 4 arms x 5 seeds at 1.5M steps (~4h at 6-wide)
	$(PY) scripts/sweep.py --configs 'configs/ppo_sr/sr_*.yaml' --seeds 1 2 3 4 5 \
	    --jobs $(JOBS) --trainer ppo_sr.train --skip-existing

sweep-sr-abl: ## epsilon and critic-conditioning ablations, hard maze, 3 seeds
	$(PY) scripts/sweep.py --configs 'configs/ppo_sr/abl_*.yaml' --seeds 1 2 3 \
	    --jobs $(JOBS) --trainer ppo_sr.train --skip-existing

eval-sr: ## 500-episode greedy eval of every ppo_sr run
	$(PY) scripts/eval_sr.py --runs 'runs/*__sr__*' --episodes 500 --seed 0

figures-sr: ## learning curves + trajectory figures
	$(PY) scripts/plot_sr.py --all --out figures/ppo_sr_curves.png
	@for m in easy medium hard; do $(PY) scripts/plot_sr_trajectories.py --maze $$m || exit 1; done

summarize-sr: ## the results tables for docs/ppo_sr_results.md
	$(PY) scripts/summarize_sr.py
	$(PY) scripts/summarize_sr.py --ablations

sweep-ct: ## Stage 2b: time-indexed potential -- TEMPORAL families, out of current scope
	$(PY) scripts/sweep.py --configs 'configs/gridnav_ct_*.yaml' --seeds $(SEEDS) --jobs $(JOBS) --skip-existing

baseline-static: ## a config-matched random baseline for every static-arm config
	@for c in configs/gridnav_c[sbu]*_*.yaml; do \
	    n=$$(basename $$c .yaml); \
	    echo "== $$n"; \
	    $(PY) scripts/eval.py --policy random --config-env $$c --episodes 2000 --seed 0 \
	        --out-json runs/random_$$n.json --quiet || exit 1; \
	done

eval-static: ## greedy AND sampling eval of every static-arm run
	$(PY) scripts/eval_sweep.py --runs 'runs/GridNav-v0__ppo_c[sbu]*_*' --episodes 500 --seed 0

summarize-static: ## week 2 baseline + all three arms, one table
	$(PY) scripts/summarize_sweep.py --runs 'runs/GridNav-v0__ppo_c_*' 'runs/GridNav-v0__ppo_c[sbu]*_*' --group \
	    --title 'Static soft constraints under full observability: shaping / exploration / curriculum' \
	    --out MD_files/week2/RESULTS_STATIC_table.md --csv runs/static_summary.csv

plot: ## the deliverable figure (your PPO vs SB3 vs random)
	$(PY) scripts/plot_curves.py \
	    --runs 'runs/GridNav-v0__ppo__*' 'runs/sb3__GridNav-v0__*' \
	    --labels 'ours (PPO)' 'SB3 PPO (oracle)' \
	    --baseline-json runs/random_baseline.json \
	    --out figures/gridnav_ppo_vs_sb3.png

plot-sb3: ## SB3-only curve — works today, before your PPO exists
	$(PY) scripts/plot_curves.py --runs 'runs/sb3__GridNav-v0__*' --labels 'SB3 PPO (oracle)' \
	    --baseline-json runs/random_baseline.json --out figures/gridnav_sb3_only.png

record: ## mp4 of the trained policy.  make record CKPT='runs/GridNav*ppo*/model.pt'
	$(PY) scripts/record.py --checkpoint '$(CKPT)' --mode video --episodes 3 --cell-px 64 --out videos/gridnav_ppo

sheet: ## contact sheet PNG.  make sheet CKPT='runs/GridNav*ppo*/model.pt'
	$(PY) scripts/record.py --checkpoint '$(CKPT)' --mode contact-sheet --cell-px 64 --out figures/rollout

watch: ## ascii rollout, zero deps.  make watch CKPT='runs/GridNav*ppo*/model.pt'
	$(PY) scripts/record.py --checkpoint '$(CKPT)' --mode ascii --episodes 2

tb: ## tensorboard over all runs
	$(PY) -m tensorboard.main --logdir runs --port 0 --bind_all

clean: ## remove caches (leaves runs/ and figures/ alone)
	find . -name __pycache__ -type d -prune -exec rm -rf {} + ; rm -rf .pytest_cache

# ------------------------------------------------ BC -> PPO-SR (branch PPO_SR_BC)
# Track A: the SAME 8-d observation and the SAME mazes as the PPO-SR study above, so
# the frozen `sr_*` results are reused as the baseline rather than retrained. The only
# new capability is `init_from`, which loads a BC actor into SRActorCritic.

test-sr-bc: ## the BC -> PPO-SR handoff spec
	$(PY) -m pytest tests/test_ppo_sr_bc.py -q

demos-sr: ## planner demonstrations for the medium and hard SR mazes
	@for m in medium hard; do \
	    $(PY) scripts/gen_demos.py --config configs/ppo_sr/sr_$$m'_sr.yaml' \
	        --mode expert --episodes $(DEMO_EPISODES) --seed 100000 \
	        --prefer-clearance 0.45 --out data/demos__sr_$$m'__expert.npz' || exit 1; \
	done

diversity-sr: ## is the demonstration set diverse, or one route jittered N times?
	@for m in medium hard; do \
	    $(PY) scripts/demo_diversity.py --dataset data/demos__sr_$$m'__expert.npz' \
	        --label sr_$$m --out-json docs/diversity/sr_$$m'.json' || exit 1; \
	done

bc-sr: ## behavioural cloning onto ppo.core.ActorCritic, 3 seeds per maze
	@for m in medium hard; do for s in 0 1 2; do \
	    $(PY) -m bc.train --dataset data/demos__sr_$$m'__expert.npz' \
	        --out runs/bcsr__$$m'__s'$$s/model.pt --epochs $(BC_EPOCHS) \
	        --batch-size 256 --lr 1e-3 --val-frac 0.1 --seed $$s --quiet || exit 1; \
	done; done

sweep-sr-bc: ## BC -> PPO and BC -> PPO-SR, medium + hard, 5 seeds
	$(PY) scripts/sweep.py --configs 'configs/ppo_sr/bcsr_*.yaml' --seeds 1 2 3 4 5 \
	    --jobs $(JOBS) --trainer ppo_sr.train --skip-existing

eval-sr-bc: ## 500-episode greedy eval of every BC-initialised run
	$(PY) scripts/eval_sr.py --runs 'runs/*__bcsr_*__*__sr__*' --episodes 500 --seed 0

eval-bc-only: ## the BC baseline itself, 0 environment steps
	@for m in medium hard; do for s in 0 1 2; do \
	    $(PY) scripts/eval_sr.py --checkpoint runs/bcsr__$$m'__s'$$s/model.pt \
	        --episodes 500 --seed 0 || exit 1; \
	done; done

cases-sr-bc: ## PPO-SR vs BC -> PPO-SR, episode-matched, cases A-D
	@for m in medium hard; do \
	    $(PY) scripts/sr_bc_cases.py --maze $$m --episodes 200 \
	        --out-json docs/diversity/cases_$$m.json || exit 1; \
	done

viewer-sr: ## matched rollouts -> the interactive artifact
	@for m in medium hard; do \
	    $(PY) scripts/rollout_sr.py --maze $$m --episodes 12 \
	        --out artifacts/src/sr_$$m.json || exit 1; \
	done
	$(PY) artifacts/src/build_sr.py

summarize-sr-bc: ## the Section A results table
	$(PY) scripts/summarize_sr.py --bc

track-a: demos-sr diversity-sr bc-sr sweep-sr-bc eval-sr-bc eval-bc-only summarize-sr-bc ## the whole Track A pipeline

# --------------------------------------------- TRACK B: obstacle-aware observation
# A DIFFERENT EXPERIMENT from Track A, not an extension of it: the policy can see
# obstacles, so its numbers answer a different question and belong in their own table.
# Checkpoints do not cross the boundary -- the observation widths differ and
# `load_state_dict(strict=True)` refuses, which is the intended guard.

test-lidar: ## the wall-ranging observation spec
	$(PY) -m pytest tests/test_lidar.py tests/test_test_mazes.py -q

mazes-b: ## generate + validate the maze bank -> ppo_sr/test_mazes.py
	$(PY) scripts/make_test_mazes.py --target 30 --seed 0 --max-attempts 300 --horizon 400

configs-b: ## the four Track B arms, from one shared base
	$(PY) scripts/make_obs_configs.py

demos-b: ## planner demonstrations across every map in the bank
	$(PY) -c "from ppo_sr.test_mazes import SPLIT; \
	    print('\n'.join(f'{m} 200' for m in SPLIT['train'])); \
	    print('\n'.join(f'{m} 100' for m in SPLIT['test'] + SPLIT['val']))" \
	    | xargs -P $(JOBS) -n 2 scripts/gen_demos_one.sh

bc-b: ## BC on the 20-map training mixture
	$(PY) -m bc.train --dataset $(wildcard data/obs/demos__*__expert.npz) \
	    --out runs/bcobs__bank/model.pt --epochs $(BC_EPOCHS_B) --batch-size 512 \
	    --lr 1e-3 --val-frac 0.1 --seed 0

sweep-b: ## 4 arms x 3 seeds on the 20-map bank
	$(PY) scripts/sweep.py --configs 'configs/ppo_sr/*obs_*.yaml' --seeds 1 2 3 \
	    --jobs $(JOBS) --trainer ppo_sr.train --skip-existing

eval-b: ## every Track B checkpoint on the UNSEEN test maps
	$(PY) scripts/eval_bank.py --runs 'runs/*__*obs_*__*__sr__*' --split test --episodes 500

figures-b: ## the maze-bank contact sheet and difficulty histogram
	$(PY) scripts/plot_bank.py

viewer-b: ## matched rollouts across the unseen test maps -> the artifact
	$(PY) scripts/rollout_bank.py --split test --episodes 8 --out artifacts/src/obs_bank.json
	$(PY) artifacts/src/build_sr.py

track-b: mazes-b configs-b demos-b bc-b sweep-b eval-b ## the whole Track B pipeline
