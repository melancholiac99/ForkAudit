#!/usr/bin/env bash
# Restore inference caches from durable outputs and resume both long AIME panels.
set -euo pipefail
q=$(cd "$(dirname "$0")" && pwd)
base=/root/data/forkaudit
g="$base/runs/qwen3-grafting-gen1-nvlink-2048-graft50"
nvme=/root/localstorage/forkaudit
py="$base/runtime/qwen3-cu128/bin/python"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for step in 10 25 50; do
    test -s "$q/eval-step$step/momentum/.complete"
    test -s "$q/eval-step$step/momentum/model.safetensors"
done
test -s "$q/momentum-50/completed.json"
test -s "$g/graft-50/completed.json"
test -s "$g/eval-step50/graft/.complete"
test -s "$g/eval-step50/graft/model.safetensors"
test -x "$py"
if [[ ${1:-} == --check ]]; then
    printf '%s\n' 'All four verified durable BF16 inference exports are present.'
    exit 0
fi
if [[ $# != 0 ]]; then
    printf '%s\n' 'Usage: resume-evaluations.sh [--check]' >&2
    exit 2
fi
if ! flock -n "$q/evaluate.lock" true; then
    printf '%s\n' 'The evaluation controller is already active.'
    exit 0
fi
exec 9>"$q/resume.lock"
flock -n 9 || exit 0
mkdir -p "$nvme"
"$py" - "$q" "$g" "$nvme" <<'PY'
import hashlib
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

q, graft, local = map(Path, sys.argv[1:])
exports=[(q/f'eval-step{step}'/'momentum',local/'aime-2048-momentum'/f'step{step}'/'momentum')
         for step in (10,25,50) if not (q/f'eval-step{step}'/'aime-results.json').is_file()]
if not (graft/'eval-step50'/'aime-results.json').is_file():
    exports.append((graft/'eval-step50'/'graft',local/'aime-2048'/'step50'/'graft'))
for source, target in exports:
    expected=(source/'.complete').read_text().strip()
    def valid(path):
        weight=path/'model.safetensors'
        marker=path/'.complete'
        if not weight.is_file() or not marker.is_file() or marker.read_text().strip()!=expected:
            return False
        with weight.open('rb') as stream:
            return hashlib.file_digest(stream,'sha256').hexdigest()==expected
    if valid(target):
        continue
    if target.exists():
        raise RuntimeError(f'An invalid local cache must be inspected: {target}')
    target.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.restore-',dir=target.parent) as folder:
        candidate=Path(folder)/target.name
        shutil.copytree(source,candidate)
        if not valid(candidate):
            raise RuntimeError(f'Checkpoint export checksum mismatch: {source}')
        candidate.rename(target)
    print('Restored',target,flush=True)
PY
bash "$q/evaluate-momentum.sh"
