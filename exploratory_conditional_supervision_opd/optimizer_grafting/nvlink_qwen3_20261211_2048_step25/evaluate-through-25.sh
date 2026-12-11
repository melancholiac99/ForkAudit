#!/usr/bin/env bash
set -euo pipefail
q=$(cd "$(dirname "$0")" && pwd)
base=/root/data/forkaudit
py="$base/runtime/qwen3-cu128/bin/python"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec 9>"$q/evaluate.lock"
flock -n 9 || exit 0
for arm in adam graft; do
    until [[ -s "$q/$arm-25/completed.json" ]]; do
      if ! pgrep -f "^bash $q/train-through-25.sh( |$)" >/dev/null; then
        printf 'Training controller exited before %s checkpoint.\n' "$arm" >&2
        exit 1
      fi
      sleep 10
    done
    CUDA_VISIBLE_DEVICES='' "$py" "$q/export-step25.py" "$arm" >>"$q/eval-step25/export-$arm.log" 2>&1
done
if [[ ! -s "$q/fixed-metrics.json" ]]; then
    CUDA_VISIBLE_DEVICES=0 "$py" "$q/score_checkpoints.py" "$q" >>"$q/eval-step25/fixed-prefix.log" 2>&1
fi
"$py" "$q/aime-fast-queue.py"
ev="$q/eval-step25"
long="$base/runs/qwen3-grafting-gen1-nvlink-7168/eval-step25"
if [[ ! -s "$ev/answer-budget.json" ]]; then
    CUDA_VISIBLE_DEVICES='' "$py" "$ev/answer_budget.py" --tokenizer "$base/assets/models/Qwen3-1.7B-boot" \
      --group 2048_step25_adam "$ev" adam --group 2048_step25_graft "$ev" graft \
      --group 7168_step25_adam "$long" adam --group 7168_step25_graft "$long" graft \
      --output "$ev/answer-budget.json"
fi
CUDA_VISIBLE_DEVICES='' "$py" "$q/summarize-step25.py"
