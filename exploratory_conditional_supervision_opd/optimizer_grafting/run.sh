#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python test_step.py
pids=()
labels=(A0 C0 A1 C1)
for gpu in "${!labels[@]}"; do
    CUDA_VISIBLE_DEVICES="$gpu" python replay.py "${labels[$gpu]}" &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
((rc == 0)) || exit 1
CUDA_VISIBLE_DEVICES=0 python displacement.py
OPENBLAS_NUM_THREADS=1 python analyze.py
