#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py="${PYTHON:-/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for arm in C G R; do
    if [[ ! -s "checkpoint_$arm.npz" ]]; then "$py" checkpoint.py "$arm"; fi
done
for arm in Base Teacher; do
    if [[ ! -s "events_$arm.npz" ]]; then "$py" events.py "$arm"; fi
done
"$py" behavior.py
"$py" distortion.py
"$py" audit.py
