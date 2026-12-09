#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
py=/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python
data=/mnt/data5/ForkAudit/block-transfer
for step in 25 1; do
    if [[ $step == 25 ]]; then
        while systemctl is-active --quiet block-transfer-native25; do sleep 10; done
    fi
    if [[ ! -f "$data/$step/verified.json" ]]; then "$py" -u snapshot.py "$step" cuda; fi
    for panel in current fixed; do
        [[ -s "step$step-$panel.json" ]] && continue
        device=cpu
        if [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then device=cuda; fi
        echo "Starting step $step $panel on $device"
        "$py" -u measure.py "$step" "$panel" "$device"
    done
done
"$py" report.py
