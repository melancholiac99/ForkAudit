#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
r=/mnt/data/ForkAudit/math-opsd
if [[ ! -x "$r/conda-env/bin/python" ]]; then mount -o loop,ro "$r/conda-env.sqfs" "$r/conda-env"; fi
export PATH="$r/conda-env/bin:$r/cuda-12.8/bin:$PATH" CUDA_HOME="$r/cuda-12.8" HF_HOME="$r/hf-cache" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=offline WANDB_DIR=/mnt/data3/ForkAudit/ordinary-opd VLLM_WORKER_MULTIPROC_METHOD=spawn TRITON_CACHE_DIR="$r/triton-cache" TORCH_EXTENSIONS_DIR="$r/torch-extensions"
mkdir -p "$WANDB_DIR"
python -m unittest -v test_objective
for arm in OPD-FKL OPD-RKL32; do python train.py "$arm"; done
python endpoints.py
