#!/usr/bin/env bash
set -euo pipefail
work=$(cd "$(dirname "$0")" && pwd)
old=${1:?2048 evaluation directory}
current="$work/../eval-step10"
base="$work/base-eval"
until [[ -s "$current/aime-results.json" ]] &&
    [[ $(find "$base" -maxdepth 1 -type f -name 'base-*.jsonl.gz' -printf '.' | wc -c) -eq 6 ]]; do sleep 30; done
exec /root/localstorage/forkaudit/env/bin/python "$work/answer_budget.py" --tokenizer "$base/base" \
    --group base "$base" base --group adam_2048 "$old" adam --group graft_2048 "$old" graft \
    --group adam_7168 "$current" adam --group graft_7168 "$current" graft \
    --output "$work/all-results.json"
