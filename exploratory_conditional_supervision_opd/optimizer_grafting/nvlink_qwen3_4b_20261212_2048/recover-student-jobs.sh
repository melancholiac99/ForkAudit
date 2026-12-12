#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 8>recover-student-jobs.lock
flock -n 8 || exit 0
stage=/dev/shm/forkaudit-scale
py=/root/data/forkaudit/runtime/qwen3-cu128/bin/python
while [[ ! -f $stage/Qwen3-4B/config.json ]]; do
    sleep 5
done
[[ ! -f $stage/env/.checked ]] || py=$stage/env/bin/python
export FORKAUDIT_REPLAY_PYTHON=$py
test -f teacher.paused
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
touch behavior/pending
bash behavior/run.sh >>behavior/run.log 2>&1 & replay=$!
"$py" -u resume_remaining.py >>remaining-eval.log 2>&1 & eval_pid=$!
status=0
wait "$eval_pid" || status=1
if [[ "$status" = 0 ]]; then
    for step in 10 25; do
        folder="eval-step$step"
        if [[ ! -s $folder/graft-budget.json ]]; then
            "$py" answer_budget.py --tokenizer "$stage/Qwen3-4B" --group "graft_$step" "$folder" graft --output "$folder/graft-budget.json"
        fi
    done
    "$py" results.py --students-only
    "$py" paired_budget.py
    "$py" full_report.py results-students.json
    cp FULL_REPORT.md efficiency.svg /mnt/data/
fi
wait "$replay" || status=1
date -Is
exit "$status"
