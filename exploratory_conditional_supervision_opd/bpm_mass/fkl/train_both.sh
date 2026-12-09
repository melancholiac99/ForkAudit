#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${BPM_MASS_ROOT:?set the new FKL run directory}"
python_bin=${GPU_PYTHON:-/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python}
for arm in BPM Mass; do
    if [[ ! -e "$BPM_MASS_ROOT/$arm/evaluation.json" ]]; then
        "$python_bin" -u fit.py "$arm" >> "$BPM_MASS_ROOT/$arm.log" 2>&1
    fi
done
touch "$BPM_MASS_ROOT/engine/done"
