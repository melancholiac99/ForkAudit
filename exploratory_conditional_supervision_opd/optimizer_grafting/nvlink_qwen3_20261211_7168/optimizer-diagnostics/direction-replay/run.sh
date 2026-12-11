#!/usr/bin/env bash
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
run=$(realpath "${1:-$dir/../..}")
py=/root/data/forkaudit/runtime/qwen3-cu128/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
exec 9>"$dir/replay.lock"
flock -n 9 || exit 0

# The long AIME protocol has priority on all four GPUs.
until [[ -s "$run/eval-step50/aime-results.json" ]] &&
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1<600 {free++} END {exit free!=4}'; do
    sleep 20
done

test -s "$dir/layout.json"
if [[ ! -s "$dir/frozen.pt" ]]; then
    CUDA_VISIBLE_DEVICES=0 "$py" "$dir/replay.py" "$run" --freeze >>"$dir/freeze.log" 2>&1
fi

run_job() {
    local gpu=$1 arm=$2 step=$3 out="$dir/$2-$3.json"
    if [[ -s "$out" ]]; then return; fi
    for attempt in 1 2; do
        if CUDA_VISIBLE_DEVICES="$gpu" "$py" "$dir/replay.py" "$run" --anchor "$arm" --checkpoint "$step" +                >>"$dir/$arm-$step.log" 2>&1 && [[ -s "$out" ]]; then
            printf '%s %s %s complete\n' "$(date -Is)" "$arm" "$step"
            return
        fi
        printf '%s %s %s attempt %s failed\n' "$(date -Is)" "$arm" "$step" "$attempt" >&2
    done
    return 1
}

run_batch() {
    local gpu=0 rc=0 jobs=()
    while (( $# )); do
        run_job "$gpu" "$1" "$2" &
        jobs+=("$!")
        gpu=$((gpu + 1))
        shift 2
    done
    for pid in "${jobs[@]}"; do
        wait "$pid" || rc=1
    done
    return "$rc"
}

run_batch base 0 adam 10 graft 10 adam 25
run_batch graft 25 adam 50 graft 50
