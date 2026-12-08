import hashlib
import json
import os
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
ROOT = Path(os.getenv('OPSD_ROOT', '/mnt/data/ForkAudit/math-opsd'))
WORK = Path(os.getenv('OPSD_CLIP', '/mnt/data3/ForkAudit/fork-branched-opd/clip-weight-target'))
CACHE = Path(os.getenv('OPSD_SCRATCH', '/dev/shm/qwen3-clip-spectrum'))
CACHE.mkdir(parents=True, exist_ok=True)
TEMP = 1.1
ARMS = ('full', 'retained', 'removed', 'target', 'weight')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else digest_stream(f)


def digest_stream(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(8 << 20), b''):
        h.update(chunk)
    return h.hexdigest()


def write(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def adapter(state):
    if state == 'Base':
        return WORK/'R-WeightOnly/initial_adapter'
    assert state == 'R@100'
    return ROOT/'run/R/checkpoint-100'


def load_model(state, spectral=False):
    dtype = torch.float32 if spectral else torch.bfloat16
    base = AutoModelForCausalLM.from_pretrained(ROOT/'models/Qwen3-1.7B', dtype=dtype,
        attn_implementation='eager' if spectral else 'flash_attention_2', local_files_only=True).cuda()
    actor = PeftModel.from_pretrained(base, adapter(state), is_trainable=True)
    for mod in actor.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.
    actor.eval()
    if not spectral:
        actor.train()
        actor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    params = {k: v for k,v in base.model.named_parameters() if v.requires_grad}
    assert params and all('lora_' in k for k in params)
    return base, actor, params


def inputs(batch):
    return sorted((WORK/'R-WeightOnly/audit_inputs').glob(f'{batch:03}-*.pt'))


def prompt_key(tokens):
    return hashlib.sha256(tokens.long().contiguous().cpu().numpy().astype('<i8').tobytes()).hexdigest()


def manifest():
    out = {}
    for state in ('Base', 'R@100'):
        h = sha(adapter(state)/'adapter_model.safetensors')
        out[state] = []
        for b in range(1,6):
            ref = json.loads((WORK/f'audit-{state}-{b}.json').read_text())
            assert h == ref['adapter_sha256']
            files = inputs(b)
            assert len(files) == 8 and {p.name: sha(p) for p in files} == ref['input_sha256']
            out[state].append(dict(batch=b, adapter_sha256=h, inputs=ref['input_sha256'], reference=ref['global_metrics']))
    return out
