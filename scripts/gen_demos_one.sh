#!/bin/bash
# One map's demonstrations. Split out so `make demos-b` can fan out with xargs -P.
# Skips a map whose artifact already exists -- gen_demos.py refuses to overwrite an
# experiment artifact, so re-running the target is idempotent rather than an error.
cd "$(dirname "$0")/.."
m=$1; n=$2
[ -f "data/obs/demos__${m}__expert.npz" ] && { echo "skip $m"; exit 0; }
mkdir -p data/obs
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
.venv/bin/python scripts/gen_demos.py --config configs/ppo_sr/obs_sr.yaml \
  --maze-name "$m" --mode expert --episodes "$n" --seed 100000 \
  --prefer-clearance 0.45 --lookahead 0.45 \
  --out "data/obs/demos__${m}__expert.npz" >/dev/null 2>&1 \
  && echo "ok $m" || { echo "FAIL $m"; exit 1; }
