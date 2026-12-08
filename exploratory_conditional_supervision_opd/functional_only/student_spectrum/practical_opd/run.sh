#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python}
export OMP_NUM_THREADS=1
"$PYTHON" -m unittest -v test_objectives
"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=4 run.py
"$PYTHON" report.py
"$PYTHON" verify_results.py
