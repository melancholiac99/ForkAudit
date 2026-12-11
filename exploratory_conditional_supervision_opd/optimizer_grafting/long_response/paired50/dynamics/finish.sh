#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
py=/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python
while [[ "$(cat /mnt/data5/ForkAudit/long-response/paired50-status)" != complete ]]; do
 "$py" extract.py
 sleep 120
done
"$py" extract.py
"$py" budget.py
while nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; do sleep 15; done
CUDA_VISIBLE_DEVICES=3 "$py" fixed.py
