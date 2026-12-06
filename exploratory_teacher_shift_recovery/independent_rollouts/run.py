import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

D = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('SELFRL_MODELS', '/mnt/data3/ForkAudit/fork-branched-opd/selfrl-opd'))
X = json.loads((D.parent / 'inputs.json').read_text())
GROUPS = ['Self', 'Simple', 'Code', 'WildChat', 'Empty-original']
DEPTHS = [32, 128, 512, 1024, 2048]
SEED = 20261207


def save(name, data):
    tmp = (D / name).with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False) + '\n')
    tmp.replace(D / name)


def model(key):
    return AutoModelForCausalLM.from_pretrained(ROOT / key, dtype=torch.bfloat16, attn_implementation='sdpa').eval().cuda()


def generate(group):
    tok = AutoTokenizer.from_pretrained(ROOT / 'student')
    m = model('student')
    names = X['groups'][group]
    names = [names[i % len(names)] for i in range(32)]
    prompts = [X['prompts'][name]['ids'] for name in names]
    if group == 'Empty-original':
        assert all(p == [151646, 151644, 151648, 198] for p in prompts)
    pad = tok.pad_token_id
    n = max(map(len, prompts))
    ids = torch.tensor([[pad]*(n-len(p))+p for p in prompts], device='cuda')
    mask = torch.tensor([[0]*(n-len(p))+[1]*len(p) for p in prompts], device='cuda')
    torch.manual_seed(SEED + GROUPS.index(group))
    out = m.generate(ids, attention_mask=mask, do_sample=True, max_new_tokens=2048,
                     temperature=1., top_p=1., top_k=0, pad_token_id=pad)[:, n:].tolist()
    rows = []
    for i, (name, y) in enumerate(zip(names, out)):
        ended = tok.eos_token_id in y
        if ended:
            y = y[:y.index(tok.eos_token_id)+1]
        rows.append(dict(i=i, name=name, prompt=X['prompts'][name]['text'], prompt_ids=prompts[i],
                         ids=y, text=tok.decode(y), finish='eos' if ended else 'length'))
    save(group+'.json', rows)
if __name__ == '__main__':
    import sys
    with torch.inference_mode():
        globals()[sys.argv[1]](sys.argv[2])
