#!/bin/bash
set -eu
cd "$(dirname "$0")"
py=../.runtime/venvs/verl-agent-20bd331b/bin/python
"$py" experiment.py split
CUDA_VISIBLE_DEVICES=0 "$py" experiment.py extract Math & a=$!
CUDA_VISIBLE_DEVICES=1 "$py" experiment.py extract WildChat & b=$!
wait "$a"; wait "$b"
for stage in fit evaluate; do
 pids=()
 for i in 0 1 2 3; do
  g=Math; if ((i>=2)); then g=WildChat; fi
  CUDA_VISIBLE_DEVICES=$i "$py" experiment.py "$stage" "$g" "$((i%2))" & pids+=($!)
 done
 for p in "${pids[@]}"; do wait "$p"; done
done
