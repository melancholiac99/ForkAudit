#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py="${PYTHON:-/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p /dev/shm/opd-cross-function
if [[ ! -s /dev/shm/opd-cross-function/F1-rank3.pt ]]; then "$py" capture.py; fi
pids=()
for spec in '0 A0' '1 A1' '2 F0' '3 F1'; do
    read -r gpu label <<< "$spec"
    if [[ ! -s "$label"_checks.json || ! -s "$label.npz" ]]; then
        CUDA_VISIBLE_DEVICES="$gpu" "$py" respond.py "$label" > "/dev/shm/opd-cross-function/$label.log" 2>&1 &
        pids+=("$!")
    fi
done
"$py" geometry.py
for p in "${pids[@]}"; do wait "$p"; done
"$py" summarize.py
