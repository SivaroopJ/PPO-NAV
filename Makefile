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

baseline: ## random-policy reference number
	$(PY) scripts/eval.py --policy random --env-id GridNav-v0 --episodes 2000 --seed 0 --out-json runs/random_baseline.json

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
