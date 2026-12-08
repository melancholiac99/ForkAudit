import hashlib, json
from pathlib import Path
import torch
import torch.distributed as dist
from historical import attach
from functional import components
from measure import before, logits


def drive(worker,batch,directory):
    valid=batch.batch['response_mask'].bool()
    a=batch.batch['advantages']
    ids=batch.batch['input_ids'][:,:-valid.shape[1]]
    masks=batch.batch['attention_mask'][:,:-valid.shape[1]].bool()
    hashes=[hashlib.sha256(b'20261207:'+x[m].long().cpu().numpy().astype('<i8').tobytes()).hexdigest()
            for x,m in zip(ids,masks,strict=True)]
    assert len(set(hashes))==len(hashes)==64
    cut=sorted(hashes)[31]
    half=torch.tensor([int(h>cut) for h in hashes],device=valid.device)
    Path(directory,'split.json').write_text(json.dumps([dict(hash=h,fold=int(i),positions=int(n)) for h,i,n in zip(hashes,half,valid.sum(1),strict=True)],indent=2))
    m,e,_=components(batch.batch['student_top_k_log_probs'][valid],a[valid])
    # Preserve the complete layout and all loss denominators. Only zero out the other half's advantages.
    for label in ('A','A0','A1','F0','F1','R0','R1','M0','M1'):
        if label=='A':
            target=a
        else:
            arm,fold=label
            target=torch.zeros_like(a)
            val={'A':a[valid],'F':m+e,'R':a[valid].double()-e,'M':m}[arm]
            target[valid]=val.to(a)
            target[half!=int(fold)]=0
        batch.meta_info['once_arm']=label
        batch.batch['advantages']=target
        out=worker.update_actor(batch)
    return out


@torch.no_grad()
def finish(actor,label,directory):
    assert actor.once_score_diff==0
    layout=actor.once_layout.hexdigest()
    if label=='A': actor.reference_layout=layout
    assert layout==actor.reference_layout
    params=[p.grad.detach() for p in actor.once_params if p.numel()]
    refs=actor.once_refs
    names=list(refs)
    sums=torch.zeros(1+len(names),device='cuda',dtype=torch.float64)
    for i,g in enumerate(params):
        for offset in range(0,g.numel(),262144):
            sl=slice(offset,offset+262144)
            v=g.reshape(-1)[sl].double()
            sums[0]+=v.dot(v)
            for j,ref in enumerate(names):
                sums[j+1]+=v.dot(refs[ref][i].reshape(-1)[sl].to(v))
    dist.all_reduce(sums)
    assert sums.isfinite().all()
    # Keep only the shards needed by remaining contrasts.
    if label in ('A0','A1','F0','F1','R0'):
        refs[label]=[g.to('cpu',copy=True) for g in params]
    if label=='R1':
        for key in ('F0','F1','R0'):del refs[key]
    if dist.get_rank()==0:
        with Path(directory,'gram.jsonl').open('a') as f:
            print(json.dumps(dict(label=label,norm2=sums[0].item(),dot=dict(zip(names,sums[1:].tolist())))),file=f)
    actor.selfrl_move=0.
    return sums[0].sqrt().float()
