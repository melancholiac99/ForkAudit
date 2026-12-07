import json
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from historical import attach
from measure import before, logits


@torch.no_grad()
def finish(actor,label,directory):
    assert actor.once_score_diff==0
    layout=actor.once_layout.hexdigest()
    params=actor.once_params
    grad=[p.grad.detach() if p.grad is not None else torch.zeros_like(p) for p in params]
    if label=='A':
        actor.common_layout=layout
        actor.cal_a=[v.clone() for v in grad]
    assert layout==actor.common_layout
    if label=='Cheap':
        actor.cal_r=[a.sub_(g) for a,g in zip(actor.cal_a,grad,strict=True)]
        del actor.cal_a
    if label=='U':
        actor.cal_u=[v.clone() for v in grad]
    refs={'norm2':grad}
    if hasattr(actor,'cal_r'):
        refs['dot_R']=actor.cal_r
    if hasattr(actor,'cal_u'):
        refs['dot_U']=actor.cal_u
    totals=torch.zeros(len(refs)+1,dtype=torch.float64,device='cuda')
    for i,g in enumerate(grad):
        for off in range(0,g.numel(),262144):
            piece=slice(off,off+262144)
            x=g.reshape(-1)[piece].double()
            for col,ref in enumerate(refs.values()):
                totals[col]+=x.dot(ref[i].reshape(-1)[piece].double())
            if label=='Cheap':
                y=actor.cal_r[i].reshape(-1)[piece].double()
                totals[-1]+=y.dot(y)
    dist.all_reduce(totals)
    record=dict(label=label,**dict(zip(refs,totals.tolist())))
    if label=='Cheap':record['R2']=totals[-1].item()
    if dist.get_rank()==0:
        with (Path(directory)/'raw.jsonl').open('a') as f:
            print(json.dumps(record,allow_nan=False),file=f)
    actor.selfrl_move=0.
    return totals[0].sqrt().float()


def drive(worker,batch,directory):
    run=Path(directory)
    a=batch.batch['advantages']
    valid=batch.batch['response_mask'].bool()
    cheap=torch.zeros_like(a)
    cheap[:,:,:1]=a[:,:,:1]
    lw=batch.batch['student_top_k_log_probs'][valid].double().log_softmax(-1)
    w=lw.exp()
    u=torch.zeros_like(a)
    u[valid]=(w*(-lw+(w*lw).sum(-1,keepdim=True))).to(a)
    def measure(label,value):
        batch.batch['advantages']=value
        batch.meta_info['once_arm']=label
        return worker.update_actor(batch)
    measure('A',a)
    measure('Cheap',cheap)
    output=measure('U',u)
    ref,ch,ent=[json.loads(l) for l in (run/'raw.jsonl').read_text().splitlines()]
    expected=json.loads((run/'reference.json').read_text())['gradient']
    assert abs(ref['norm2']/expected-1)<.002
    if ent['dot_R']**2/(ent['norm2']*ch['R2'])>=.2:
        for seed in range(20261231,20261239):
            indices=np.random.default_rng(seed).choice(len(valid),4,replace=False).tolist()
            sub=torch.zeros_like(a)
            sub[indices]=16*(a[indices]-cheap[indices])
            with (run/'probes.jsonl').open('a') as f:
                print(json.dumps(dict(seed=seed,indices=indices)),file=f)
            output=measure(str(seed),sub)
    return output
