#!/bin/bash
set -euo pipefail
r=/mnt/data/ForkAudit/math-opsd
if [[ ! -x "$r/conda-env/bin/python" ]]; then mount -o loop,ro "$r/conda-env.sqfs" "$r/conda-env"; fi
export PATH="$r/conda-env/bin:$r/cuda-12.8/bin:$PATH" CUDA_HOME="$r/cuda-12.8" HF_HOME="$r/hf-cache" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=offline WANDB_DIR=/mnt/data3/ForkAudit/r-tcr-training VLLM_WORKER_MULTIPROC_METHOD=spawn TRITON_CACHE_DIR="$r/triton-cache" TORCH_EXTENSIONS_DIR="$r/torch-extensions"
mkdir -p "$WANDB_DIR"
cd /mnt/data3/ForkAudit/repel-code/exploratory_math_opsd/evidence/r_tcr
python -m unittest test_gradient
python train.py
python finish.py
