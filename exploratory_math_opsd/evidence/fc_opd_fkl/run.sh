#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
r=/mnt/data/ForkAudit/math-opsd
if [[ ! -x "$r/conda-env/bin/python" ]]; then mount -o loop,ro "$r/conda-env.sqfs" "$r/conda-env"; fi
export PATH="$r/conda-env/bin:$r/cuda-12.8/bin:$PATH" CUDA_HOME="$r/cuda-12.8" HF_HOME="$r/hf-cache" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=offline WANDB_DIR=/mnt/data3/ForkAudit/fc-opd-fkl VLLM_WORKER_MULTIPROC_METHOD=spawn TRITON_CACHE_DIR="$r/triton-cache" TORCH_EXTENSIONS_DIR="$r/torch-extensions"
mkdir -p "$WANDB_DIR"
python -m unittest -v test_objective test_runtime
python windows.py &
watcher=$!
python train.py FC-OPD-FKL
wait "$watcher"
python endpoints.py
