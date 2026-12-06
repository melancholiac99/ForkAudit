#!/bin/bash
set -eu
cd "$(dirname "$0")"
py=../../.runtime/venvs/verl-agent-20bd331b/bin/python
export OMP_NUM_THREADS=1
"$py" fit_priors.py match
pids=()
for i in 0 1 2 3; do
 g=Math; if (( i>=2 )); then g=WildChat; fi
 CUDA_VISIBLE_DEVICES=$i "$py" fit_priors.py "$g" "$((i%2))" & pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
