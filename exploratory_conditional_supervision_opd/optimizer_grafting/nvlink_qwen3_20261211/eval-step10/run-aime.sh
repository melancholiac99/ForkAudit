#!/usr/bin/env bash
set -euo pipefail
destination=$(cd "$(dirname "$0")" && pwd)
environment=/root/localstorage/forkaudit/env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export VLLM_CACHE_ROOT=/root/localstorage/forkaudit/aime-vllm
export CPATH="$environment/python-dev/usr/include/python3.12:$environment/python-dev/usr/include${CPATH:+:$CPATH}"
ulimit -c 0
cd /tmp
pids=()
for gpu in 0 1 2 3; do
    arm=adam
    if (( gpu>=2 )); then arm=graft; fi
    lane=$((gpu%2))
    CUDA_VISIBLE_DEVICES="$gpu" "$environment/bin/python" "$destination/aime.py" "$arm" "$lane" >>"$destination/aime-$arm-$lane.log" 2>&1 &
    pids+=("$!")
    sleep 3
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
