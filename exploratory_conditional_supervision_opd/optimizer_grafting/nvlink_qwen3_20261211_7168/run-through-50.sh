#!/usr/bin/env bash
set -euo pipefail
base=/root/data/forkaudit
run=$(cd "$(dirname "$0")" && pwd)
environment=/root/localstorage/forkaudit/env
py="$environment/bin/python"
export CPATH="$environment/python-dev/usr/include/python3.12:$environment/python-dev/usr/include${CPATH:+:$CPATH}"
export CUDA_HOME=/usr/local/cuda HF_HOME="$base/huggingface" HF_HUB_OFFLINE=1 HYDRA_FULL_ERROR=1
cd /root/opd/ForkAudit-small/exploratory_conditional_supervision_opd/optimizer_grafting/preflight
args=("$base/src/opd-reference-fast"
      "$base/assets/models/Qwen3-1.7B-pinned"
      "$base/assets/models/Qwen3-4B-Non-Thinking-RL-Math-Step500"
      "$base/src/Rethinking-OPD/datasets/dapo-math-17k.parquet"
      "$base/src/Rethinking-OPD/datasets/test_data/AIME24/test.parquet")
config=(--max-response-length 7168 --gpus 4 --rollout-cuda-graph --disable-activation-offload)
if [[ ! -s "$run/resume-config-check/resolved.yaml" ]]; then
    "$py" train.py "${args[@]}" "$run/resume-config-check" --arm adam --steps 50 \
        --resume-from "$run/adam-10/checkpoints/global_step_10" --configure-only "${config[@]}"
fi
until nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>600 {busy=1} END {exit busy}'; do sleep 5; done
for arm in adam graft; do
    if [[ ! -s "$run/$arm-50/completed.json" ]]; then
        "$py" train.py "${args[@]}" "$run/$arm-50" --arm "$arm" --steps 50 \
            --resume-from "$run/$arm-10/checkpoints/global_step_10" "${config[@]}"
    fi
done
