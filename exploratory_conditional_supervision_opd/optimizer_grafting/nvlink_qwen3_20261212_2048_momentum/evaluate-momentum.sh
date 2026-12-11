#!/usr/bin/env bash
set -euo pipefail
q=$(cd "$(dirname "$0")" && pwd)
base=/root/data/forkaudit
g="$base/runs/qwen3-grafting-gen1-nvlink-2048-graft50"
py="$base/runtime/qwen3-cu128/bin/python"
evalpy="$py"
if [[ -s /root/localstorage/forkaudit/env/.aime-runtime-verified ]]; then
    evalpy=/root/localstorage/forkaudit/env/bin/python
fi
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec 9>"$q/evaluate.lock"
flock -n 9 || exit 0
until [[ -s "$q/momentum-50/completed.json" ]]; do
    pgrep -f "^bash $q/run-momentum.sh( |$)" >/dev/null || exit 1
    sleep 5
done
export FORKAUDIT_EVAL_GRAFT50=0
while [[ ! -s "$g/graft-50/completed.json" ]] &&
      pgrep -f "^bash $g/run-graft50.sh( |$)" >/dev/null; do sleep 5; done
if [[ -s "$g/graft-50/completed.json" ]]; then
    export FORKAUDIT_EVAL_GRAFT50=1
fi
wait_for_export() {
    local marker=$1 controller=$2
    until [[ -s "$marker" ]]; do
        pgrep -f "^bash $controller( |$)" >/dev/null || return 1
        sleep 5
    done
}
if [[ ! -s "$q/fixed-metrics.json" ]] ||
    [[ "$FORKAUDIT_EVAL_GRAFT50" == 1 && ! -s "$g/fixed-metrics.json" ]]; then
    touch "$q/fixed-prefix-reserved"
    (
        trap 'rm -f "$q/fixed-prefix-reserved"' EXIT
        if [[ ! -s "$q/fixed-metrics.json" ]]; then
            for step in 10 25 50; do
                wait_for_export "$q/eval-step$step/momentum/.complete" "$q/prepare-exports.sh"
            done
            CUDA_VISIBLE_DEVICES=0 "$py" "$q/score_checkpoints.py" "$q"
        fi
        if [[ "$FORKAUDIT_EVAL_GRAFT50" == 1 && ! -s "$g/fixed-metrics.json" ]]; then
            wait_for_export "$g/eval-step50/graft/.complete" "$g/run-graft50.sh"
            CUDA_VISIBLE_DEVICES=0 "$py" "$g/score_checkpoints.py" "$g"
        fi
    ) >>"$q/fixed-prefix.log" 2>&1 &
    score=$!
else
    score=
fi
"$evalpy" "$q/aime-fast-queue.py" &
queue=$!
(
    while [[ ! -s "$q/eval-step10/aime-results.json" || ! -s "$q/eval-step25/aime-results.json" ||
             ! -s "$q/eval-step50/aime-results.json" || ! -s "$q/fixed-metrics.json" ]]; do
        kill -0 "$queue" 2>/dev/null || exit 1
        sleep 5
    done
    CUDA_VISIBLE_DEVICES='' "$evalpy" "$q/summarize-momentum.py"
) >>"$q/report-controller.log" 2>&1 &
report=$!
wait "$queue"
if [[ -n "$score" ]]; then wait "$score"; fi
if [[ "$FORKAUDIT_EVAL_GRAFT50" == 1 ]]; then
    CUDA_VISIBLE_DEVICES='' "$evalpy" "$g/summarize-graft50.py"
fi
wait "$report"
