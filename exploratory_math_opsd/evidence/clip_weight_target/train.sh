#!/bin/bash
set -euo pipefail
r=/mnt/data/ForkAudit/math-opsd
[[ -x "$r/conda-env/bin/python" ]] || mount -o loop,ro "$r/conda-env.sqfs" "$r/conda-env"
w=/mnt/data3/ForkAudit/fork-branched-opd/clip-weight-target
mkdir -p "$w"/{cache,tmp}
export PATH="$r/conda-env/bin:$r/cuda-12.8/bin:$PATH" CUDA_HOME="$r/cuda-12.8" HF_HOME="$r/hf-cache" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=offline WANDB_DIR="$w" VLLM_WORKER_MULTIPROC_METHOD=spawn TRITON_CACHE_DIR="$r/triton-cache" TORCH_EXTENSIONS_DIR="$r/torch-extensions" TMPDIR="$w/tmp" XDG_CACHE_HOME="$w/cache" MPLCONFIGDIR="$w/cache/mpl"
cd "$(dirname "$0")"
python -m unittest -v test_gradient
for arm in R-WeightOnly R-TargetOnly; do python train.py "$arm" 100; done
