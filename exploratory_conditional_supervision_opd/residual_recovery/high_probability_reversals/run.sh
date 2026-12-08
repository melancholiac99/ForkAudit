#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py="${PYTHON:-/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python}"
cache=/dev/shm/opd-high-probability-reversals
mkdir -p "$cache"
score() {
    if [[ ! -f "$cache/$2.npz" ]]; then
        CUDA_VISIBLE_DEVICES="$1" "$py" forward.py "$2" > "$cache/$2.log" 2>&1
    fi
}
score 0 support
pids=()
for spec in '0 Base' '1 Teacher' '2 A' '3 F'; do
    read -r gpu arm <<< "$spec"
    score "$gpu" "$arm" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
score 0 M
OPENBLAS_NUM_THREADS=1 "$py" evaluate_forks.py
"$py" verify.py
"$py" token_examples.py
