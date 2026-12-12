#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec 9>behavior/run.lock
flock -n 9 || exit 0
py=${FORKAUDIT_REPLAY_PYTHON:-/dev/shm/forkaudit-scale/env/bin/python}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
touch behavior/pending
trap 'rm -f behavior/pending' EXIT
for arm in adam momentum; do
    until [[ -s $arm-continue50/completed.json ]]; do sleep 10; done
done
pids=()
for fold in 0 1; do
    (
        until [[ $(nvidia-smi -i "$fold" --query-gpu=memory.used --format=csv,noheader,nounits) -lt 500 ]]; do sleep 3; done
        if [[ ! -s behavior/fold$fold.json ]]; then
            CUDA_VISIBLE_DEVICES=$fold "$py" -u behavior/replay.py "$fold" >>"behavior/fold$fold.log" 2>&1
        fi
    ) &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if [[ "$failed" == 1 ]]; then exit 1; fi
"$py" behavior/summarize.py
cp behavior/REPORT.md /mnt/data/behavior-replay-qwen4b.md
date -Is
