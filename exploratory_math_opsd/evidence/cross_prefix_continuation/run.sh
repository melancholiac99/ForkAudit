#!/bin/bash
set -eu
cd "$(dirname "$0")"
r=/mnt/data/ForkAudit/math-opsd
export PATH="$r/conda-env/bin:$r/cuda-12.8/bin:$PATH" CUDA_HOME="$r/cuda-12.8" HF_HOME="$r/hf-cache" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn TRITON_CACHE_DIR="$r/triton-cache" TORCH_EXTENSIONS_DIR="$r/torch-extensions"
[[ -s prefixes.json ]] || python evaluate.py select
for model in R@100 R-extension@200 R-noclip@100; do
   CUDA_VISIBLE_DEVICES=0 python evaluate.py "$model" 0 >"/tmp/cross-$model-0.log" 2>&1 & p=$!
   CUDA_VISIBLE_DEVICES=1 python evaluate.py "$model" 1 >"/tmp/cross-$model-1.log" 2>&1 & q=$!
   rc=0; wait "$p" || rc=1; wait "$q" || rc=1; [[ $rc == 0 ]] || exit 1
done
python analyze.py
