#!/usr/bin/env bash
set -eu
d=$(cd "$(dirname "$0")" && pwd)
p=/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python
w=/dev/shm/opd-param-direction
pids=()
for i in 0 1 2 3; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$p" "$d/predict.py" "$i" >"$w/worker-$i.log" 2>&1 &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
