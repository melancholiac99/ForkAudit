#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=/mnt/data/ForkAudit/math-opsd
mountpoint -q /mnt/data3 || mount /mnt/data3
if [[ ! -x "$root/conda-env/bin/python" ]]; then
    mount -o loop,ro "$root/conda-env.sqfs" "$root/conda-env"
fi
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
exec "$root/conda-env/bin/python" probe.py "$@"
