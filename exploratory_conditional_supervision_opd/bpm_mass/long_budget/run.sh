#!/usr/bin/env bash
# This entry point can also resume an interrupted evaluation from its saved suffixes.
set -euo pipefail
cd -- "$(dirname -- "$0")"
experiment_dir=$(cd .. && pwd)
repo_dir=$(cd ../../.. && pwd)
gpu_python=${GPU_PYTHON:-"$repo_dir/.runtime/venvs/verl-agent-20bd331b/bin/python"}
grader_python=${GRADER_PYTHON:-/mnt/data/ForkAudit/math-opsd/conda-env/bin/python}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONPATH="$experiment_dir${PYTHONPATH:+:$PYTHONPATH}"
"$gpu_python" -u generate.py
for arm in Base BPM Mass Strict; do
    "$grader_python" evaluate.py "$arm"
done
"$grader_python" evaluate.py summary
"$grader_python" report.py
