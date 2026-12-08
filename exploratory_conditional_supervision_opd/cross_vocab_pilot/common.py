import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from assets import HERE, STORE, TEACHER

BASE = Path('/mnt/data3/ForkAudit/fork-branched-opd/selfrl-opd')
STUDENT = BASE/'student'
MATH = Path('/mnt/data2/ForkAudit/math-opsd/math500/test.jsonl')
ARMS = ('Direct-1','Functional-1')
PROMPT = r'Please reason step by step, and put your final answer within \boxed{}.'


def save(path, data):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def math_rows():
    rows = list(map(json.loads, MATH.read_text().splitlines()))
    assert len({r['unique_id'] for r in rows}) == 500
    return sorted(rows, key=lambda r:hashlib.sha256(('cv1:'+r['unique_id']).encode()).digest())[:128]


def message(text):
    return [{'role':'user','content':text}]


def question(text):
    return message(text+'\n\n'+PROMPT)


def model(path, device='cpu', dtype=torch.bfloat16):
    net = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, local_files_only=True,
                attn_implementation='sdpa', trust_remote_code=False)
    return net.to(device).eval()


def tokenizer(path):
    return AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)


def tokens(tok, msg):
    return tok.apply_chat_template(msg,add_generation_prompt=True,tokenize=True)


def padded(rows, pad, device, left=False):
    x = torch.full((len(rows),max(map(len,rows))),pad,device=device,dtype=torch.long)
    mask = torch.zeros_like(x)
    for i,row in enumerate(rows):
        j = x.size(1)-len(row) if left else 0
        x[i,j:j+len(row)] = torch.as_tensor(row,device=device)
        mask[i,j:j+len(row)] = 1
    return x, mask
