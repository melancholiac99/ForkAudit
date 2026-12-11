#!/usr/bin/env bash
set -euo pipefail
q=$(cd "$(dirname "$0")" && pwd)
py=/root/localstorage/forkaudit/env/bin/python
exec 9>"$q/aime-watchdog.lock"
flock -n 9 || exit 0
incident="$q/aime-watchdog.incidents.log"
record() { printf '%s %s\n' "$(date -Is)" "$*" >>"$incident"; }
running() {
    pgrep -f "^$py $q/aime-fast-queue.py( |$)" >/dev/null
}
results_ready() {
    for step in 10 25 50; do [[ -s "$q/eval-step$step/aime-results.json" ]] || return 1; done
    [[ $(find "$q/answer-budget/base-eval" -maxdepth 1 -name 'base-*.jsonl.gz' -printf '.' | wc -c) -eq 6 ]]
}
has_workers() {
    pgrep -f "^$py $q/(eval-step(10|25|50)|answer-budget/base-eval)/aime.py( |$)" >/dev/null ||
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>600 {busy=1} END {exit !busy}'
}
attempts=0
reported_wait=0
while ! results_ready; do
    if running; then
        reported_wait=0
    elif has_workers; then
        if (( reported_wait == 0 )); then
            record "Queue stopped with live workers. Waiting for their shards."
            reported_wait=1
        fi
    elif (( attempts < 2 )); then
        attempts=$((attempts+1))
        record "Queue stopped before all results were ready. Restart $attempts; verified final shards will be reused."
        "$py" "$q/aime-fast-queue.py" >>"$q/aime-fast-queue.log" 2>&1 &
        sleep 10
    else
        record "Queue stopped after two restarts. Inspect aime-fast-queue.log and the failed shard logs."
        exit 1
    fi
    sleep 30
done
until [[ -s "$q/aime-learning-curve.json" && -s "$q/answer-budget/all-results.json" && -s "$q/comparison.json" ]]; do
    if ! pgrep -f "^$py $q/(summarize-curve.py|compare-budgets.py)( |$)" >/dev/null; then
        if [[ ! -s "$q/aime-learning-curve.json" ]]; then
            "$py" "$q/summarize-curve.py" || { record "Learning-curve validation failed."; exit 1; }
        fi
        if [[ ! -s "$q/comparison.json" ]]; then
            "$py" "$q/compare-budgets.py" || { record "Budget comparison failed."; exit 1; }
        fi
    fi
    if [[ ! -s "$q/answer-budget/all-results.json" ]] &&
       ! pgrep -f "^$py $q/answer-budget/answer_budget.py( |$)|^bash $q/answer-budget/run-analysis.sh( |$)" >/dev/null; then
        bash "$q/answer-budget/run-analysis.sh" /root/data/forkaudit/runs/qwen3-grafting-gen1-nvlink-20261211-135026/eval-step10 ||
            { record "Budget replay validation failed."; exit 1; }
    fi
    sleep 30
done
printf '%s\n' "$(date -Is)" >"$q/aime-watchdog.completed"
