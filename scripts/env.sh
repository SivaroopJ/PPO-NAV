# Source this for an interactive shell when you are not going through `make`:
#     source scripts/env.sh
#
# Keeps the same thread pin and CUDA lockout the Makefile applies. See the
# Makefile header for why these must be environment variables rather than
# torch.set_num_threads() calls.

_PPO_NAV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=""
export PYTHONHASHSEED=0

export PATH="${_PPO_NAV_ROOT}/.venv/bin:${PATH}"

echo "ppo-nav env ready: $(python --version 2>&1), ${OMP_NUM_THREADS} threads, CUDA disabled"
unset _PPO_NAV_ROOT
