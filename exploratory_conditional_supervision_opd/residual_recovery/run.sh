#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
vol=/mnt/data3/ForkAudit/fork-branched-opd
python=/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python
tmp=/dev/shm/opd-residual-recovery
mkdir -p "$tmp"
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
merge() {
  local src="$1" arm="$2"
  PYTHONPATH="$src/backend" "$python" -m verl.model_merger merge --backend fsdp --local_dir "$src/checkpoints/global_step_50/actor" --target_dir "$tmp/$arm"
}
merge "$vol/short-prefix-opd/baseline-2048" A > "$tmp/merge_A.log" 2>&1 & a=$!
merge "$vol/conditional-supervision/C/formal" C > "$tmp/merge_C.log" 2>&1 & c=$!
CUDA_VISIBLE_DEVICES=0 "$python" "$d/score.py" Base
CUDA_VISIBLE_DEVICES=1 "$python" "$d/score.py" Teacher F & s1=$!
CUDA_VISIBLE_DEVICES=2 "$python" "$d/score.py" R M & s2=$!
CUDA_VISIBLE_DEVICES=3 "$python" "$d/score.py" G & s3=$!
wait "$a" && wait "$c"
CUDA_VISIBLE_DEVICES=0 "$python" "$d/score.py" A C
wait "$s1" && wait "$s2" && wait "$s3"
