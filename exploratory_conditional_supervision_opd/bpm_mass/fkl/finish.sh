#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${BPM_MASS_ROOT:?set the new FKL run directory}"
python_bin=${GPU_PYTHON:-/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python}
export PYTHONPATH="$BPM_MASS_ROOT/grader:$(cd .. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
export BPM_SCRATCH="$BPM_MASS_ROOT"
for arm in BPM Mass; do
    test -s "$BPM_MASS_ROOT/$arm/evaluation.json"
done
# Each long-budget engine requests 91% of a card. If only one card has
# that capacity, process the two independent arms there in succession.
generate_arm() {
    local arm=$1
    local preferred=$2
    local gpu total free
    while true; do
        for gpu in "$preferred" "$((1-preferred))"; do
            exec 9>"$BPM_MASS_ROOT/long-gpu-$gpu.lock"
            if flock -n 9; then
                read -r total free < <(nvidia-smi -i "$gpu" --query-gpu=memory.total,memory.free --format=csv,noheader,nounits | tr -d ',')
                if ((100*free >= 91*total)); then
                    echo "$arm using GPU $gpu"
                    CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" -u evaluate.py generate "$arm"
                    return
                fi
            fi
            exec 9>&-
        done
        sleep 15
    done
}
generate_arm BPM 0 > "$BPM_MASS_ROOT/long-BPM.log" 2>&1 &
bpm_pid=$!
generate_arm Mass 1 > "$BPM_MASS_ROOT/long-Mass.log" 2>&1 &
mass_pid=$!
status=0
wait "$bpm_pid" || status=1
wait "$mass_pid" || status=1
if ((status)); then exit 1; fi
for arm in Base BPM Mass; do "$python_bin" -u evaluate.py grade "$arm"; done
"$python_bin" -u evaluate.py report
"$python_bin" -u verify.py
