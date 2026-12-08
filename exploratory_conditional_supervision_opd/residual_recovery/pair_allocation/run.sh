#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python}
export OMP_NUM_THREADS=1
export PAIR_ALLOCATION_SCRATCH=${PAIR_ALLOCATION_SCRATCH:-/dev/shm/opd-pair-allocation-v1}
mkdir -p "$PAIR_ALLOCATION_SCRATCH"
stage() {
    local pids=() status=0
    for r in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$r "$PYTHON" replay.py "$1" "$r" > "$PAIR_ALLOCATION_SCRATCH/$1-$r.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    return "$status"
}
stage single
"$PYTHON" select_policy.py
stage joint
"$PYTHON" summarize.py
"$PYTHON" verify_archive.py
