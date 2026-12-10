#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
py=/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python
while systemctl is-active --quiet opd-delay-sampling26; do sleep 10; done
"$py" -u sample.py
"$py" -u frozen_step.py
"$py" report.py
