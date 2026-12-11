#!/usr/bin/env bash
set -euo pipefail
base=/root/data/forkaudit
run=$(cd "$(dirname "$0")" && pwd)
previous="$base/runs/qwen3-grafting-gen1-nvlink-20261211-135026/eval-step10"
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
if [[ ! -s "$run/config-check/resolved.yaml" ]]; then
    "$py" train.py "${args[@]}" "$run/config-check" --arm graft --steps 10 --configure-only "${config[@]}"
fi
until "$py" "$previous/summarize_aime.py" >"$previous/summary.log" 2>&1; do sleep 45; done
while nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>600 {busy=1} END {exit !busy}'; do sleep 10; done
if [[ ! -s "$run/smoke/completed.json" ]]; then
    "$py" train.py "${args[@]}" "$run/smoke" --arm graft --steps 2 "${config[@]}"
fi
for arm in adam graft; do
    if [[ ! -s "$run/$arm-10/completed.json" ]]; then
        "$py" train.py "${args[@]}" "$run/$arm-10" --arm "$arm" --steps 10 "${config[@]}"
    fi
done
