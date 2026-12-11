#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
py=/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python
export CUDA_VISIBLE_DEVICES=2,3 HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
r=/mnt/data5/ForkAudit/long-response/batch-scale-v1
if [[ ! -f "$r/quarters.json" ]]; then "$py" replay.py --quarters; fi
until [[ -s "$r/results.json" ]]; do sleep 15; done
"$py" batch_curve.py
