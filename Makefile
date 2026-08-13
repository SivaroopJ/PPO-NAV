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
SEEDS   ?= 1 2 3

export OMP_NUM_THREADS      = $(THREADS)
export MKL_NUM_THREADS      = $(THREADS)
export OPENBLAS_NUM_THREADS = $(THREADS)
export NUMEXPR_NUM_THREADS  = $(THREADS)
export CUDA_VISIBLE_DEVICES =
export PYTHONHASHSEED       = 0

.PHONY: help setup test test-env test-ppo ref ref-fast check-ref cartpole gridnav sb3 baseline plot plot-sb3 record sheet watch tb clean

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

# MuJoCo rendering needs a GL backend, and EGL here needs the GPUs VISIBLE --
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
	    --out RESULTS_CONSTRAINTS_table.md --csv runs/constraints_summary.csv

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

# --- week 2: dynamic goals (PLAN_Week2.md section 6) -------------------------

sweep-dynamic-goal: ## 13 dynamic-goal configs x 3 seeds, 7-wide
	$(PY) scripts/sweep.py --configs 'configs/gridnav_dg_*.yaml' 'configs/gridnav_dgc_*.yaml' \
	    --seeds $(SEEDS) --jobs $(JOBS) --skip-existing

transfer-dynamic-goal: ## train-speed x eval-speed matrix (eval only, minutes)
	$(PY) scripts/transfer_matrix.py \
	    --checkpoints 'runs/GridNav-v0__ppo_dg_*/model.pt' \
	    --axis env.goal_move_every --values 0 1 2 3 \
	    --metric optimality_ratio --out RESULTS_DYNAMIC_GOAL_transfer.md

summarize-dynamic-goal: ## cross-config table
	$(PY) scripts/summarize_sweep.py --runs 'runs/GridNav-v0__ppo_dg*' --group \
	    --title 'Week 2, task 3: dynamic goals' \
	    --out RESULTS_DYNAMIC_GOAL_table.md --csv runs/dynamic_goal_summary.csv

# --- week 2: partial observability (PLAN_Week2.md section 7) -----------------

sweep-partial-obs: ## 9 window x frame-stack configs x 3 seeds, 7-wide
	$(PY) scripts/sweep.py --configs 'configs/gridnav_po_*.yaml' --seeds $(SEEDS) --jobs $(JOBS) --skip-existing

baseline-partial-obs: ## one shared random baseline (the window does not change the dynamics)
	$(PY) scripts/eval.py --policy random --config-env configs/gridnav_po_full_fs1.yaml \
	    --episodes 2000 --seed 0 --out-json runs/random_gridnav_po.json

summarize-partial-obs: ## cross-config table
	$(PY) scripts/summarize_sweep.py --runs 'runs/GridNav-v0__ppo_po_*' --group \
	    --title 'Week 2, task 4: partial observability' \
	    --out RESULTS_PARTIAL_OBS_table.md --csv runs/partial_obs_summary.csv
