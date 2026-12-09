"""Prepare new calibration/test prompts with the archived generation and scoring recipe."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/'full_model_pc'
sys.path.insert(0,str(PREVIOUS))
from inputs import ASSETS,CACHE,forward,load_model

FRESH=CACHE.parent/'pc-fusion'
FRESH.mkdir(exist_ok=True)


def choose():
    previous=json.loads((PREVIOUS/'Base_prompts.json').read_text())
    excluded={r['id'] for r in previous}
    panel=json.loads((HERE.parent/'predictor_corrector_preflight/results.json').read_text())['blocks']
    seen={r['sha'] for r in previous}
    tokenizer=AutoTokenizer.from_pretrained(ASSETS/'student')
    data=pq.read_table(ASSETS/'train.parquet').to_pylist()
    rows=[]
    for index in np.random.default_rng(20261210).permutation(len(data)-8000)+8000:
        row=data[index];qid=row['extra_info']['index']
        if qid in excluded or f'q{qid}' in panel:
            continue
        tokens=tokenizer.apply_chat_template(row['prompt'],add_generation_prompt=True,tokenize=True)
        sha=hashlib.sha256(np.asarray(tokens,dtype='<i4').tobytes()).hexdigest()
        if len(tokens)>192 or sha in seen:
            continue
        seen.add(sha)
        excluded.add(qid)
        rows.append(dict(id=qid,sha=sha,prompt=tokens))
        if len(rows)==64:
            return rows
    raise ValueError('insufficient unique prompts')


@torch.no_grad()
def prepare(stage):
    rows=choose()
    model=load_model(stage)
    for start in range(0,len(rows),4):
        batch=rows[start:start+4]
        width=max(len(r['prompt']) for r in batch)
        x=torch.full((len(batch),width),151643,device='cuda',dtype=torch.long)
        mask=torch.zeros_like(x)
        for i,r in enumerate(batch):
            x[i,-len(r['prompt']):]=torch.tensor(r['prompt'],device='cuda')
            mask[i,-len(r['prompt']):]=1
        seq=model.generate(x,attention_mask=mask,do_sample=False,min_new_tokens=24,max_new_tokens=24,pad_token_id=151643)
        for r,tok in zip(batch,seq[:,width:].tolist()):
            r['tokens']=tok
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
    torch.save(rows,FRESH/(stage+'.tmp'))
    (FRESH/(stage+'.tmp')).replace(FRESH/(stage+'.pt'))
    (HERE/(stage+'_inputs.json')).write_text(json.dumps([{k:r[k] for k in ('id','sha','prompt','tokens')} for r in rows]))
    print(stage,'prepared',flush=True)


if __name__=='__main__':
    torch.set_float32_matmul_precision('highest')
    prepare(sys.argv[1])
