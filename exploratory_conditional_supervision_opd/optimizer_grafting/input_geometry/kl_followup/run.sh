#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=""
py=${PYTHON:-/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python}
"$py" features.py
"$py" compare.py
"$py" report.py
