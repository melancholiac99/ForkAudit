#!/usr/bin/env bash
set -euo pipefail
q=$(cd "$(dirname "$0")" && pwd)
envroot=/root/localstorage/forkaudit/env
py="$envroot/bin/python"
backend=/root/data/forkaudit/src/opd-reference-fast/vendor/.build/verl-full
if [[ ! -e "$envroot" && -s /root/data/forkaudit/runtime/training-ready.txt ]]; then
    mkdir -p "$(dirname "$envroot")"
    ln -s /root/data/forkaudit/runtime/qwen3-cu128 "$envroot"
fi
until ! pgrep -f '^/root/localstorage/forkaudit/env/bin/python -m pip install( |$)' >/dev/null; do sleep 10; done
export CUDA_HOME=/usr/local/cuda OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
"$py" - <<'PY'
import torch, transformers, vllm, pyarrow
from math_verify import parse, verify
assert torch.__version__.startswith('2.8.0') and torch.version.cuda == '12.8'
assert vllm.__version__ == '0.11.0' and transformers.__version__ == '4.57.3'
assert pyarrow.__version__ == '22.0.0'
assert torch.cuda.is_available() and torch.cuda.device_count() == 4
for gpu in range(4):
    assert torch.ones(1, device=f'cuda:{gpu}').item() == 1
assert verify(parse('$17$'), parse('$17$'))
print('Evaluation imports and all four CUDA devices passed', flush=True)
PY
PYTHONPATH="$backend" "$py" -m verl.model_merger --help >/dev/null
test -r "$envroot/python-dev/usr/include/python3.12/Python.h"
"$py" "$q/prepare-aime-fast.py"
"$py" - "$q" <<'PY'
import os, sys
from pathlib import Path
from tempfile import TemporaryDirectory
run = Path(sys.argv[1])
target = Path('/root/data/forkaudit/assets/models/Qwen3-1.7B-boot')
link = run/'answer-budget/base-eval/base'
assert target.is_dir() and (target/'model.safetensors.index.json').is_file()
if link.resolve() != target:
    if link.is_symlink() or not link.exists():
        with TemporaryDirectory(dir=link.parent) as staging:
            temp = Path(staging)/'base'
            temp.symlink_to(target, target_is_directory=True)
            os.replace(temp, link)
    else:
        raise FileExistsError(f'Base path has been replaced by a regular file or directory: {link}')
PY
bash "$q/watch-aime.sh"
(
    flock 9
    for output in aime-learning-curve.json comparison.json answer-budget/all-results.json; do
        if [[ ! -s "$q/$output" ]]; then
            printf 'Evaluation watchdog ended before writing %s\n' "$output" >&2
            exit 1
        fi
    done
) 9>"$q/aime-watchdog.lock"
"$py" "$q/final-report/make_final_report.py" "$q"
