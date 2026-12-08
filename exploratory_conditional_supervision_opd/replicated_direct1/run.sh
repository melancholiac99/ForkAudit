#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=${PYTHON:-/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python}
scratch=/mnt/data4/ForkAudit/replicated-direct1
mkdir -p "$scratch"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
job() { CUDA_VISIBLE_DEVICES="$1" "$py" worker.py "${@:2}"; }
pids=()
for f in 0 1; do
  (job "$f" "$f" && job "$f" "$f" 2 3) >"$scratch/ref-and-reps-$f.log" 2>&1 &
  pids+=("$!")
  job "$((2+f))" "$f" 0 1 >"$scratch/reps-$f.log" 2>&1 &
  pids+=("$!")
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
(( rc == 0 )) || exit 1
"$py" analyze.py
