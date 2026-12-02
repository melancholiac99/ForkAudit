#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
r=/mnt/data/ForkAudit/math-opsd
w=/mnt/data3/ForkAudit/fork-branched-opd/clip-weight-target
export PATH="$r/conda-env/bin:$r/cuda-12.8/bin:$PATH" CUDA_HOME="$r/cuda-12.8" HF_HOME="$r/hf-cache" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TMPDIR="$w/tmp" XDG_CACHE_HOME="$w/cache" MPLCONFIGDIR="$w/cache/mpl" TRITON_CACHE_DIR="$r/triton-cache" TORCH_EXTENSIONS_DIR="$r/torch-extensions" VLLM_WORKER_MULTIPROC_METHOD=spawn
while [[ ! -s "$w/R-TargetOnly/trained.json" || ! -s "$w/R-WeightOnly/trained.json" ]]; do sleep 30; done
[[ -s "$w/delivery.json" ]] || python finish.py
python retire_instance.py release
