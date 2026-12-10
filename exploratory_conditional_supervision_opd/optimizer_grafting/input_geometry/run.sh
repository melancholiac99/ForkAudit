#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=""
py=${PYTHON:-/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python}
# Running directly prepares missing inputs; the live run uses a separate
# preparation service and starts replay after the checksummed snapshots exist.
"$py" -u prepare.py
for s in 1 25; do
    t=$((s==1 ? 1 : 26))
    if [[ ! -e step$t.json ]]; then "$py" -u head_response.py "$s"; fi
done
"$py" summary.py
