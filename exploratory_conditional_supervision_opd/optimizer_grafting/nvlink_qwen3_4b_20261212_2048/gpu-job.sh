#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=$1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
envroot=/root/data/forkaudit/runtime/qwen3-cu128
if [[ -s /dev/shm/forkaudit-scale/env/bin/python && -f /dev/shm/forkaudit-scale/env/.checked ]]; then envroot=/dev/shm/forkaudit-scale/env; fi
export CPATH="$envroot/python-dev/usr/include/python3.12:$envroot/python-dev/usr/include"
export VLLM_CACHE_ROOT=$PWD/eval-vllm-cache FORKAUDIT_EVAL_GPU_MEMORY=.95
py=$envroot/bin/python
arm=$2
step=$3
cache=/dev/shm/forkaudit-scale
case $arm in
base) model=$cache/Qwen3-4B ;;
teacher) model=$cache/Qwen3-4B-Non-Thinking-RL-Math-Step500 ;;
*) model=$PWD/eval-step$step/$arm; test -s "$model/.complete";;
esac
fast="$cache/$arm-$step-bf16"
if [[ -s $fast/.complete && -s $model/.complete ]] && cmp -s "$fast/.complete" "$model/.complete"; then model="$fast"; fi
export SCALE_EVAL_DIR=$PWD/eval-step$step FORKAUDIT_EVAL_MODEL=$model
mkdir -p "$SCALE_EVAL_DIR"
if [[ $4 == fixed ]]; then
  "$py" -c 'from fixed import score, BASE, ROOT; score("base",BASE,ROOT/"base-fixed.json")'
else
  "$py" aime.py "$arm" "$4"
fi
