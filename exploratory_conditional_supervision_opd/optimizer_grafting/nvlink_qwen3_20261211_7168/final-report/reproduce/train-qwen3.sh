#!/usr/bin/env bash
set -euo pipefail
runtime=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$runtime")
envroot="$runtime/qwen3-cu128"
py="$envroot/bin/python"
launch="$runtime/source/exploratory_conditional_supervision_opd/optimizer_grafting/preflight/train.py"
student="$root/assets/models/Qwen3-1.7B-boot"
teacher="$root/assets/models/Qwen3-4B-Non-Thinking-RL-Math-Step500"
data="$root/src/Rethinking-OPD/datasets/dapo-math-17k.parquet"
validation="$root/src/Rethinking-OPD/datasets/test_data/AIME24/test.parquet"
export HF_HOME="$root/huggingface" HF_HUB_OFFLINE=1 CUDA_HOME=/usr/local/cuda HYDRA_FULL_ERROR=1
export CPATH="$envroot/python-dev/usr/include/python3.12:$envroot/python-dev/usr/include${CPATH:+:$CPATH}"
if [[ ${1:-} == --check ]]; then
    "$py" - "$student" "$teacher" "$data" "$validation" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

import codetiming, datasets, flash_attn, ray, torch, torchdata, transformers, triton, vllm, wandb
import vllm._C
from safetensors import safe_open
from transformers import AutoTokenizer

expected = ('2.8.0+cu128', '12.8', '0.11.0', '4.57.3', '2.8.3', '2.50.0', '3.4.0')
actual = (torch.__version__, torch.version.cuda, vllm.__version__, transformers.__version__,
          flash_attn.__version__, ray.__version__, triton.__version__)
assert actual == expected, (expected, actual)
assert torch.cuda.is_available() and torch.cuda.device_count() == 4
assert all('A800' in torch.cuda.get_device_name(i) for i in range(4))
student, teacher, data, validation = map(Path, sys.argv[1:])
for model in (student, teacher):
    index = json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    for shard in set(index.values()):
        with safe_open(model/shard, framework='pt', device='cpu') as f:
            assert set(f.keys()) == {k for k, value in index.items() if value == shard}
    assert json.loads((model/'config.json').read_text())['tie_word_embeddings']
assert AutoTokenizer.from_pretrained(student, local_files_only=True).get_vocab() == (
    AutoTokenizer.from_pretrained(teacher, local_files_only=True).get_vocab()
)
for path, sha in ((data, '039f3afd689c846985bd2bf58e55a2210a8b08a1a9e1f60dbc07107a5f341925'),
                  (validation, 'dc3ae15e0236828eb95033a68aab60e19da7ea1afdaad80e26924e5f82d3d96f')):
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == sha
print('Verified runtime', actual, 'with four A800 GPUs and both model indices')
PY
    check_dir=$(mktemp -d "$runtime/.launch-check.XXXXXX")
    "$py" "$launch" "$root/src/opd-reference-fast" "$student" "$teacher" "$data" "$validation" \
        "$check_dir/config" --arm graft --steps 50 --save-steps 5 10 25 50 --gpus 4 --max-response-length 7168 \
        --rollout-cuda-graph --disable-activation-offload --configure-only
    rg -q '^  max_response_length: 7168$' "$check_dir/config/resolved.yaml"
    rg -q '^  total_training_steps: 50$' "$check_dir/config/resolved.yaml"
    printf 'Verified 7168 training config: %s\n' "$check_dir/config/resolved.yaml"
    exit 0
fi
if (( $# < 1 )); then
    printf 'Usage: %s --check | OUTPUT_DIR --arm adam|graft --steps 1|2|10|50 [options]\n' "$0" >&2
    exit 2
fi
test -s "$runtime/training-ready.txt"
output=$1
shift
exec "$py" "$launch" "$root/src/opd-reference-fast" "$student" "$teacher" "$data" "$validation" "$output" \
    --gpus 4 --max-response-length 7168 --rollout-cuda-graph --disable-activation-offload "$@"
