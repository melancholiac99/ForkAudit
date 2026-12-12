#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec 7>replay.lock
flock -n 7 || exit 0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
until [[ -f capture-25/done && -f capture-10/done ]]; do sleep 4;done
py=/dev/shm/forkaudit-scale/env/bin/python
pids=()
for i in 0 1 2 3;do
 k=$((10+15*(i/2)))
 src=$((1+i%2))
 CUDA_VISIBLE_DEVICES=$i "$py" -u replay.py $k $src >worker-$i.log 2>&1 &
 pids+=($!)
done
status=0
for p in "${pids[@]}";do wait "$p" || status=1;done
exit "$status"
