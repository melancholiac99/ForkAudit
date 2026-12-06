#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
py=../../.runtime/venvs/verl-agent-20bd331b/bin/python
measure() {
    local gpu=$1 group=$2
    while [[ ! -f "$group.json" ]]; do sleep 2; done
    CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 "$py" score.py "$group"
}
(measure 0 Empty-original && measure 0 Self) & a=$!
measure 1 WildChat & b=$!
measure 2 Simple & c=$!
measure 3 Code & d=$!
for pid in "$a" "$b" "$c" "$d"; do wait "$pid"; done
OMP_NUM_THREADS=4 "$py" aggregate.py
