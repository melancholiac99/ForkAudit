import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import torch
import torch.distributed as dist
from measure import before, logits
from historical import attach as verify
from functional import components


def attach(batch, original, directory):
    verify(batch,original,directory)
    mask=batch.batch['response_mask'].bool()
    def get(key):
        return batch.batch[key][mask].cpu()
    with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
        p=Path(tmp)/'scores.pt'
        s=torch.cat([get('student_top_k_log_probs'),get('student_other_lp')[:,None]],1)
        t=torch.cat([get('teacher_on_student_log_probs'),get('teacher_other_lp')[:,None]],1)
        torch.save((get('student_top_k_ids'),s,t,original[mask].cpu()),p)
        subprocess.run([sys.executable,Path(__file__).with_name('frozen_local.py'),p,Path(directory)/'local.json'],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'))
    return original


def drive(worker,batch,directory):
    mask=batch.batch['response_mask'].bool()
    a=batch.batch['advantages']
    m,e,_=components(batch.batch['student_top_k_log_probs'][mask],a[mask])
    f=torch.zeros_like(a)
    f[mask]=(m+e).to(a)
    for label,adv in [('A',a),('Functional',f)]:
        batch.meta_info['once_arm']=label
        batch.batch['advantages']=adv
        out=worker.update_actor(batch)
    return out


@torch.no_grad()
def finish(actor,label,directory):
    assert actor.once_score_diff==0
    layout=actor.once_layout.hexdigest()
    params=[p.grad.detach() for p in actor.once_params if p.numel()]
    if label=='A':
        actor.reference_layout=layout
        actor.reference_grads=[p.cpu().clone() for p in params]
    assert layout==actor.reference_layout
    sums=torch.zeros(2,dtype=torch.double,device='cuda')
    for p,ref in zip(params,actor.reference_grads,strict=True):
        for x,y in zip(p.flatten().split(262144),ref.flatten().split(262144),strict=True):
            y=y.to(sums)
            sums[0]+=y.dot(y)
            d=x.double()-y
            sums[1]+=d.dot(d)
    dist.all_reduce(sums)
    if label=='Functional' and dist.get_rank()==0:
        ref,diff=sums.sqrt().tolist()
        directory=Path(directory)
        expected=json.loads((directory/'reference.json').read_text())['gradient']
        assert abs(sums[0].item()/expected-1)<.002
        (directory/'gradient.json').write_text(json.dumps(dict(reference_norm=ref,error_norm=diff,relative_error=diff/ref)))
    actor.selfrl_move=0.
    return sums[0].sqrt().float()
