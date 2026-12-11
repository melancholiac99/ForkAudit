#!/usr/bin/env bash
set -euo pipefail
q=$(cd "$(dirname "$0")" && pwd)
py=/root/data/forkaudit/runtime/qwen3-cu128/bin/python
cp="$q/momentum-50/checkpoints"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec 9>"$q/exports.lock"
flock -n 9 || exit 0
for step in 10 25 50; do
    until [[ -s "$cp/latest_checkpointed_iteration.txt" ]] &&
      [[ $(<"$cp/latest_checkpointed_iteration.txt") =~ ^[0-9]+$ ]] &&
      (( $(<"$cp/latest_checkpointed_iteration.txt") >= step )); do
       if ! pgrep -f "^bash $q/run-momentum.sh( |$)" >/dev/null; then
         printf 'Momentum controller stopped before saving step %s.\n' "$step" >&2
         exit 1
       fi
       sleep 10
    done
    "$py" "$q/export-momentum.py" "$step" >>"$q/eval-step$step/export.log" 2>&1
done
