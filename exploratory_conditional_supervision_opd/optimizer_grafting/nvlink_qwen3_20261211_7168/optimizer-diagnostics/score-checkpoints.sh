#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
q=$(dirname "$d")
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=/root/localstorage/forkaudit/env/bin/python
for step in 25 50; do
    mkdir -p "$q/eval-step$step"
    for arm in adam graft; do
        source="$q/$arm-50/checkpoints/global_step_$step/actor"
        target="$q/eval-step$step/$arm-fp32"
        if [[ ! -s "$target/model.safetensors.index.json" ]]; then
            PYTHONPATH=/root/localstorage/forkaudit/eval-export-backend "$py" -m verl.model_merger merge \
                --backend fsdp --local_dir "$source" --target_dir "$target" >"$d/export-$arm-$step.log" 2>&1
        fi
    done
done
"$py" "$d/score_checkpoints.py" "$q"
