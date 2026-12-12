#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 8>capture.lock
flock -n 8 || exit 0
py=/dev/shm/forkaudit-scale/env/bin/python
s=../../qwen3-4b-scale-2048
until [[ -s $s/graft-formal/verified.json && -s verified-10.json && -s verified-25.json ]];do sleep 4;done
for k in 10 25;do
  if [[ ! -s capture-$k/done ]]; then
    until nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |awk '$1>600{busy=1}END{exit busy}';do sleep 3;done
    date -Is
    "$py" capture.py "$k"
  fi
done
date -Is
