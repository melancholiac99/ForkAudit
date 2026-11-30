#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
r=/mnt/data/ForkAudit/math-opsd
export PATH="$r/conda-env/bin:$PATH" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -m unittest -v test_probe
pids=()
for rank in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="$rank" python probe.py --lane "$rank" --lanes 4 >"/mnt/data3/ForkAudit/r-finite-lane-$rank.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
((status == 0))
python summarize.py
