#!/usr/bin/env bash
set -euo pipefail
q=$(cd "$(dirname "$0")" && pwd)
base=/root/data/forkaudit
old="$base/runs/qwen3-grafting-gen1-nvlink-20261211-135026"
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
config=(--steps 25 --max-response-length 2048 --gpus 4 --rollout-cuda-graph --disable-activation-offload)
for arm in adam graft; do
    cp="$old/$arm-10/checkpoints/global_step_10"
    probe="$q/preflight/$arm"
    if [[ ! -s "$probe/resolved.yaml" ]]; then
      "$py" "$launcher" "${args[@]}" "$probe" "${config[@]}" --arm "$arm" --resume-from "$cp" --configure-only
    fi
    "$py" "$q/check-config.py" "$old/$arm-10/resolved.yaml" "$probe/resolved.yaml" "$cp"
done
until nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>600 {busy=1} END{exit busy}'; do sleep 5; done
for arm in adam graft; do
   if [[ ! -s "$q/$arm-25/completed.json" ]]; then
      printf '%s %s continuation starting\n' "$(date -Is)" "$arm"
      "$py" "$launcher" "${args[@]}" "$q/$arm-25" "${config[@]}" \
        --arm "$arm" --resume-from "$old/$arm-10/checkpoints/global_step_10"
      printf '%s %s continuation complete\n' "$(date -Is)" "$arm"
   fi
done
