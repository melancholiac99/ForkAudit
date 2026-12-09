"""Frozen checkpoints, new prompt split and common-prefix teacher scores."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
VOL = Path('/mnt/data3/ForkAudit/fork-branched-opd')
ASSETS = VOL/'selfrl-opd'
CACHE = Path('/mnt/data5/ForkAudit/full-model-pc')
CACHE.mkdir(parents=True, exist_ok=True)
ACTOR = VOL/'short-prefix-opd/baseline-2048/checkpoints/global_step_25/actor'


def load_model(stage):
    model = AutoModelForCausalLM.from_pretrained(ASSETS/('teacher' if stage=='teacher' else 'student'),
        dtype=torch.float32, attn_implementation='sdpa').eval()
    if stage=='A25':
        pieces = [torch.load(ACTOR/f'model_world_size_4_rank_{i}.pt', map_location='cpu',
                             weights_only=False, mmap=True) for i in range(4)]
        with torch.no_grad():
            for name, p in model.named_parameters():
                pos = 0
                for part in pieces:
                    tensor = part[name]
                    assert tensor.placements[0].is_shard(dim=0) and tensor.dtype==p.dtype
                    v = tensor.to_local()
                    p[pos:pos+len(v)].copy_(v)
                    pos += len(v)
                assert pos==len(p)
    return model.cuda()


def prompts():
    tokenizer = AutoTokenizer.from_pretrained(ASSETS/'student')
    data = pq.read_table(ASSETS/'train.parquet').to_pylist()
    panel = json.loads((HERE.parent/'predictor_corrector_preflight/results.json').read_text())['blocks']
    seen, out = set(), []
    for i in np.random.default_rng(20261209).permutation(len(data)-8000)+8000:
        r=data[i]
        key=r['extra_info']['index']
        if f'q{key}' in panel:
            continue
        tok=tokenizer.apply_chat_template(r['prompt'],add_generation_prompt=True,tokenize=True)
        fp=hashlib.sha256(np.asarray(tok,dtype='<i4').tobytes()).hexdigest()
        if fp in seen or len(tok)>192:
            continue
        seen.add(fp)
        out.append(dict(id=key,prompt=tok,sha=fp))
        if len(out)==48:
            return out
    raise ValueError('insufficient distinct prompts')


def forward(model, row):
    x=torch.tensor(row['prompt']+row['tokens'][:-1],device='cuda')[None]
    hidden=model.model(x,use_cache=False).last_hidden_state[0,-len(row['tokens']):]
    return model.lm_head(hidden)


@torch.no_grad()
def prepare(stage):
    rows=prompts()
    model=load_model(stage)
    for start in range(0,len(rows),4):
        batch=rows[start:start+4]
        width=max(len(r['prompt']) for r in batch)
        x=torch.full((len(batch),width),151643,device='cuda',dtype=torch.long)
        mask=torch.zeros_like(x)
        for n,r in enumerate(batch):
            x[n,-len(r['prompt']):]=torch.tensor(r['prompt'],device='cuda')
            mask[n,-len(r['prompt']):]=1
        y=model.generate(x,attention_mask=mask,do_sample=False,max_new_tokens=24,
                         min_new_tokens=24,pad_token_id=151643)
        for r,tokens in zip(batch,y[:,width:].tolist()):
            r['tokens']=tokens
    for r in rows:
        z=forward(model,r)
        val,ids=z.topk(16)
        r.update(ids=ids.cpu(),old=val.cpu(),lp=(val-z.logsumexp(-1,keepdim=True)).cpu())
    del model
    torch.cuda.empty_cache()
    teacher=load_model('teacher')
    for r in rows:
        z=forward(teacher,r)
        r['t']=z.gather(-1,r['ids'].cuda()).cpu()
        r['lq']=r['t']-z.logsumexp(-1,keepdim=True).cpu()
    torch.save(rows,CACHE/(stage+'.tmp'))
    (CACHE/(stage+'.tmp')).replace(CACHE/(stage+'.pt'))
    (HERE/(stage+'_prompts.json')).write_text(json.dumps([{k:r[k] for k in ('id','sha','prompt','tokens')} for r in rows]))
    print(stage,'prepared',flush=True)


if __name__=='__main__':
    torch.set_float32_matmul_precision('highest')
    prepare(sys.argv[1])
