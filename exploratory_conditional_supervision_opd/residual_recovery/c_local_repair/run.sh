#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python}
scratch=${OPD_REPAIR_SCRATCH:-/dev/shm/opd-c-local-repair}
mkdir -p "$scratch"
pids=()
for rank in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$rank OMP_NUM_THREADS=1 "$PYTHON" run.py "$rank" > "$scratch/worker$rank.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
