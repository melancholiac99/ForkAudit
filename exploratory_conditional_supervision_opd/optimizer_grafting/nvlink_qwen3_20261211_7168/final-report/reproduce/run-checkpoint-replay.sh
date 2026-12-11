#!/usr/bin/env bash
set -euo pipefail
work=$(cd "$(dirname "$0")" && pwd)
run=$(dirname "$work")
py=/root/data/forkaudit/runtime/qwen3-cu128/bin/python
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec 9>"$work/checkpoint-replay.lock"
flock -n 9 || exit 0
output="$work/checkpoint-answer-budget.json"
[[ -s "$output" ]] && exit 0
until [[ -s "$run/eval-step50/aime-results.json" ]]; do sleep 20; done
groups=()
for step in 10 25 50; do
    for arm in adam graft; do
        groups+=(--group "${arm}${step}" "$run/eval-step$step" "$arm")
    done
done
exec "$py" "$work/answer_budget.py" --tokenizer /root/data/forkaudit/assets/models/Qwen3-1.7B-boot \
    "${groups[@]}" --output "$output"
