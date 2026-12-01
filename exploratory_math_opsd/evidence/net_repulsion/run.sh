#!/bin/bash
set -eu
cd /mnt/data3/ForkAudit/repel-code/exploratory_math_opsd/evidence/net_repulsion
while systemctl is-active --quiet forkaudit-tcr-resume-training; do sleep 3; done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1
p=/mnt/data/ForkAudit/math-opsd/conda-env/bin/python
pids=()
for i in 0 1 2 3; do
 CUDA_VISIBLE_DEVICES=$i "$p" probe.py --rank "$i" >/mnt/data3/ForkAudit/net-repulsion-lane-"$i".log 2>&1 &
 pids+=($!)
done
rc=0; for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" = 0
"$p" report.py
