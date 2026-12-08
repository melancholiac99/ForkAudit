#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
py=${PYTHON:-/mnt/data/ForkAudit/math-opsd/conda-env/bin/python}
export OMP_NUM_THREADS=1
pids=()
for gpu in 0 1 2 3; do
    state=Base
    if ((gpu >= 2)); then state=R@100; fi
    fold=$((gpu % 2))
    batches=(1 3 5)
    if ((fold)); then batches=(2 4); fi
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        "$py" replay.py "$state" "${batches[@]}"
        "$py" spectrum.py "$state" "$fold"
    ) &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
((status == 0))
"$py" report.py
