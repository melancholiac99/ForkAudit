#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
py=${PYTHON:-/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python}
for step in 1 5 10 25 50; do
    "$py" ../block_transfer/snapshot.py "$step" cuda
done
for step in 10 25; do
    "$py" prepare.py "$step"
done
for condition in long 10 25; do
    "$py" evaluate.py "$condition"
done
for step in 1 5 10 25 50; do
    "$py" historical.py "$step"
done
"$py" -m unittest test_geometry -v
"$py" report.py
for condition in long 10 25; do
    "$py" factorial.py "$condition"
done
"$py" followup_report.py
"$py" prepare.py 5
"$py" confirm.py
"$py" confirmation_report.py
