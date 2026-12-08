#!/usr/bin/env bash
set -eu
d=$(cd "$(dirname "$0")" && pwd)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
p=/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python
if [[ ${1:-} == --ca ]]; then
    if [[ ! -f "$d/ca_fold0.json" || ! -f "$d/ca_fold1.json" ]]; then
        "$p" -c 'import torch; n=torch.cuda.device_count(); assert n >= 4, f"Historical replay requires 4 visible CUDA devices; found {n}"'
        if [[ ! -s /tmp/opd-student-spectrum-ca/coeff.pt ]]; then
            "$p" "$d/capture.py" --ca
        fi
        "$p" -m torch.distributed.run --standalone --nproc-per-node=4 "$d/spectrum.py" --ca
    fi
    exec "$p" "$d/report.py"
fi
exec "$p" -m torch.distributed.run --standalone --nproc-per-node=4 "$d/spectrum.py"
