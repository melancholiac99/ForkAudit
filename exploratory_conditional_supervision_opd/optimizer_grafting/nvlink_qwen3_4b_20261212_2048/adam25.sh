#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec 9>adam25.lock
flock -n 9 || exit 0
export FORKAUDIT_MAX_SEQS=64
worker(){
 local gpu=$1 lane=$2
 until [[ $(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) -lt 500 ]];do sleep 2;done
 date -Is;echo "GPU $gpu adam 25 lane $lane"
 bash gpu-job.sh "$gpu" adam 25 "$lane" >>"adam-25-$lane.log" 2>&1
}
worker 1 0 & a=$!
worker 0 1 & b=$!
wait "$a"; wait "$b"
