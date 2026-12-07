import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
import torch.distributed as dist
from historical import attach as verify
from measure import before,logits
from solve import SEEDS


def attach(batch,original,directory):
    verify(batch,original,directory)
    mask=batch.batch['response_mask'].bool()
    def sel(key):
        return batch.batch[key][mask].detach().cpu()
    s=torch.cat([sel('student_top_k_log_probs'),sel('student_other_lp')[:,None]],1)
    t=torch.cat([sel('teacher_on_student_log_probs'),sel('teacher_other_lp')[:,None]],1)
    with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
        path=Path(tmp)/'scores.pt'
        torch.save((sel('student_top_k_ids'),s,t),path)
        subprocess.run([sys.executable,Path(__file__).with_name('solve.py'),path],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'))
        data=torch.load(path)
    # Keep the eight reconstructed rows on the driver only, before actor RPC.
    global fits
    fits=data.pop('adv')
    (Path(directory)/'fit.json').write_text(json.dumps(data,allow_nan=False))
    return original


def drive(worker,batch,directory):
    valid=batch.batch['response_mask'].bool()
    a=batch.batch['advantages']
    err=fits-a[valid].cpu()[None]
    batch.meta_info['once_arm']='A'
    output=worker.update_actor(batch)
    for kind in ['full',*range(20261210,20261218)]:
        sign=1
        if kind!='full':
            gen=torch.Generator().manual_seed(kind)
            sign=(torch.randint(2,(int(valid.sum()),1),generator=gen)*2-1)
        new=torch.zeros_like(a)
        for i,seed in enumerate(SEEDS):
            new[valid]=(err[i]*sign).to(new)
            batch.batch['advantages']=new
            batch.meta_info['once_arm']=f'{kind}:{seed}'
            output=worker.update_actor(batch)
    return output


def gram(vectors):
    total=torch.zeros((len(vectors),len(vectors)),dtype=torch.double,device='cuda')
    for i,p in enumerate(vectors[0]):
        for start in range(0,p.numel(),131072):
            block=torch.stack([r[i].reshape(-1)[start:start+131072] for r in vectors]).to(device='cuda',dtype=torch.double)
            total.add_(block@block.T)
    dist.all_reduce(total)
    return total.cpu().tolist()


@torch.no_grad()
def finish(actor,label,directory):
    layout=actor.once_layout.hexdigest()
    if label=='A':
        actor.common_layout=layout
        actor.pg=[];actor.lg=[]
    assert actor.once_score_diff==0 and layout==actor.common_layout
    grad=[p.grad.detach().cpu().clone() for p in actor.once_params if p.numel()]
    actor.pg.append(grad)
    full=label=='A' or label.startswith('full:')
    if full:
        actor.lg.append([torch.cat(actor.once_log).cpu()])
    if label=='A' or label.endswith(':88'):
        param=gram(actor.pg)
        rec=dict(label=label,param=param,logit=gram(actor.lg) if full else None)
        if dist.get_rank()==0:
            with (Path(directory)/'raw.jsonl').open('a') as f:print(json.dumps(rec,allow_nan=False),file=f)
        actor.pg.clear();actor.lg.clear()
    actor.selfrl_move=0.
    # Native optimizer is bypassed; this return value is logging only.
    return torch.zeros((),device='cuda')
