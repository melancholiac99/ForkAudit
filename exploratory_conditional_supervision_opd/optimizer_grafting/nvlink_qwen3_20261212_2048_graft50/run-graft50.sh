#!/usr/bin/env bash
set -euo pipefail
q=$(cd "$(dirname "$0")" && pwd)
base=/root/data/forkaudit
runs="$base/runs"
previous="$runs/qwen3-grafting-gen1-nvlink-2048-step25/graft-25"
momentum="$runs/qwen3-grafting-gen1-nvlink-2048-momentum"
envroot="$base/runtime/qwen3-cu128"
py="$envroot/bin/python"
export HF_HOME="$base/huggingface" HF_HUB_OFFLINE=1 CUDA_HOME=/usr/local/cuda HYDRA_FULL_ERROR=1
export CPATH="$envroot/python-dev/usr/include/python3.12:$envroot/python-dev/usr/include${CPATH:+:$CPATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3
exec 9>"$q/train.lock"
flock -n 9 || exit 0
launcher="$q/source/exploratory_conditional_supervision_opd/optimizer_grafting/preflight/train.py"
cp="$previous/checkpoints/global_step_25"
args=("$base/src/opd-reference-fast" "$base/assets/models/Qwen3-1.7B-boot"
      "$base/assets/models/Qwen3-4B-Non-Thinking-RL-Math-Step500"
      "$base/src/Rethinking-OPD/datasets/dapo-math-17k.parquet"
      "$base/src/Rethinking-OPD/datasets/test_data/AIME24/test.parquet")
config=(--arm graft --steps 50 --max-response-length 2048 --gpus 4 --rollout-cuda-graph
        --disable-activation-offload --resume-from "$cp")
if [[ ! -s "$q/preflight/resolved.yaml" ]]; then
    "$py" "$launcher" "${args[@]}" "$q/preflight" "${config[@]}" --configure-only
fi
"$py" "$q/check-config.py" "$previous/resolved.yaml" "$q/preflight/resolved.yaml" "$cp"
while [[ ! -s "$momentum/momentum-50/completed.json" ]]; do
    pgrep -f "^bash $momentum/run-momentum.sh( |$)" >/dev/null || exit 1
    sleep 5
done
until nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
    awk '$1>600 {busy=1} END{exit busy}'; do sleep 5; done
if [[ ! -s "$q/graft-50/completed.json" ]]; then
    printf '%s Starting Grafting continuation from step 25\n' "$(date -Is)"
    "$py" "$launcher" "${args[@]}" "$q/graft-50" "${config[@]}"
fi
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$py" "$q/export-step50.py" graft >>"$q/eval-step50/export.log" 2>&1
