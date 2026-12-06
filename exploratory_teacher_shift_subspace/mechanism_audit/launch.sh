#!/bin/bash
set -eu
cd "$(dirname "$0")"
py=../../.runtime/venvs/verl-agent-20bd331b/bin/python
export OMP_NUM_THREADS=1
for stage in reproduce newbases run; do
 if [[ $stage = newbases ]]; then "$py" audit.py newbases; continue; fi
 pids=()
 for i in 0 1 2 3; do
  g=Math; if (( i >= 2 )); then g=WildChat; fi
  CUDA_VISIBLE_DEVICES=$i "$py" audit.py "$stage" "$g" "$((i%2))" & pids+=($!)
 done
 for p in "${pids[@]}"; do wait "$p"; done
done
