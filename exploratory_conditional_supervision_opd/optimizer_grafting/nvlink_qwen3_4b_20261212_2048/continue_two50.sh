#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>gpu.lock
flock 9
py=/dev/shm/forkaudit-scale/env/bin/python
for arm in adam momentum; do
    until nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>500 {busy=1} END{exit busy}'; do
        sleep 3
    done
    date -Is
    echo "Starting $arm continuation from step 25 through step 50"
    OMP_NUM_THREADS=2 "$py" -u resume50.py "$arm"
done
date -Is
