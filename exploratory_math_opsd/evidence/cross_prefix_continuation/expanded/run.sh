#!/bin/bash
set -eu
cd "$(dirname "$0")"
r=/mnt/data/ForkAudit/math-opsd
export PATH="$r/conda-env/bin:$r/cuda-12.8/bin:$PATH" CUDA_HOME="$r/cuda-12.8" HF_HOME="$r/hf-cache" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn TRITON_CACHE_DIR="$r/triton-cache" TORCH_EXTENSIONS_DIR="$r/torch-extensions"
[[ -s prefixes.json ]] || python expand.py select
gpu_count=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
[[ "$gpu_count" -gt 0 ]]
for model in R@100 R-extension@200 R-noclip@100; do
    if [[ "$gpu_count" -eq 1 ]]; then
        for lane in 0 1; do
            CUDA_VISIBLE_DEVICES=0 python expand.py "$model" "$lane" >>"/tmp/expanded-$model-$lane.log" 2>&1
        done
        continue
    fi
    CUDA_VISIBLE_DEVICES=0 python expand.py "$model" 0 >>"/tmp/expanded-$model-0.log" 2>&1 & a=$!
    CUDA_VISIBLE_DEVICES=1 python expand.py "$model" 1 >>"/tmp/expanded-$model-1.log" 2>&1 & b=$!
    rc=0
    wait "$a" || rc=1
    wait "$b" || rc=1
    [[ $rc == 0 ]] || exit 1
done
python score.py
