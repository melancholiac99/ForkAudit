#!/usr/bin/env bash
set -euo pipefail
q=$(cd "$(dirname "$0")" && pwd)
base=/root/data/forkaudit
old="$base/runs/qwen3-grafting-gen1-nvlink-20261211-135026"
prior="$base/runs/qwen3-grafting-gen1-nvlink-2048-step25"
envroot="$base/runtime/qwen3-cu128"
py="$envroot/bin/python"
export HF_HOME="$base/huggingface" HF_HUB_OFFLINE=1 CUDA_HOME=/usr/local/cuda HYDRA_FULL_ERROR=1
export CPATH="$envroot/python-dev/usr/include/python3.12:$envroot/python-dev/usr/include${CPATH:+:$CPATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3
exec 9>"$q/train.lock"
flock -n 9 || exit 0
launcher="$q/source/exploratory_conditional_supervision_opd/optimizer_grafting/preflight/train.py"
args=("$base/src/opd-reference-fast" "$base/assets/models/Qwen3-1.7B-boot"
      "$base/assets/models/Qwen3-4B-Non-Thinking-RL-Math-Step500"
      "$base/src/Rethinking-OPD/datasets/dapo-math-17k.parquet"
      "$base/src/Rethinking-OPD/datasets/test_data/AIME24/test.parquet")
config=(--arm momentum --steps 50 --save-steps 10 25 50 --max-response-length 2048 --gpus 4
        --rollout-cuda-graph --disable-activation-offload)
if [[ ! -s "$q/preflight/resolved.yaml" ]]; then
    "$py" "$launcher" "${args[@]}" "$q/preflight" "${config[@]}" --configure-only
fi
"$py" "$q/check-config.py" "$old/adam-10/resolved.yaml" "$q/preflight/resolved.yaml"
until [[ -s "$prior/eval-step25/aime-results.json" ]] &&
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
        awk '$1>600 {busy=1} END{exit busy}'; do sleep 5; done
if [[ ! -s "$q/momentum-50/completed.json" ]]; then
    printf '%s Starting 50-step Momentum training on four GPUs\n' "$(date -Is)"
    "$py" "$launcher" "${args[@]}" "$q/momentum-50" "${config[@]}"
fi
printf '%s Momentum training complete\n' "$(date -Is)"
