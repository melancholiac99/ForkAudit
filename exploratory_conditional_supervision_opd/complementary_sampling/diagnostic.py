import hashlib
import json
import statistics
import time
import tracemalloc
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from measure import before, logits
from sampling import ARMS, group_positions, group_stats, mask_ranks

FIRST = 20261230


def attach(batch, original, directory):
    valid=batch.batch['response_mask'].bool().cpu()
    def get(key):
        return batch.batch[key].detach().cpu()[valid]
    s,t=get('student_top_k_log_probs'),get('teacher_on_student_log_probs')
    assert (s[:,:-1]>=s[:,1:]).all()
    torch.testing.assert_close(original.cpu()[valid],s.softmax(-1)*(t-s),rtol=2e-5,atol=2e-5)
    hashes={k:hashlib.sha256(batch.batch[k].contiguous().cpu().numpy().tobytes()).hexdigest()
            for k in ('input_ids','response_mask','student_top_k_ids','student_top_k_log_probs','teacher_on_student_log_probs')}
    hashes.update(trajectories=len(valid),states=int(valid.sum()))
    root=Path(directory)
    assert hashes==json.loads((root/'expected_batch.json').read_text())
    (root/'batch.json').write_text(json.dumps(hashes,indent=2))
    return original


def drive(worker,batch,directory):
    run=Path(directory)
    original=batch.batch['advantages']
    valid=batch.batch['response_mask'].bool()
    ids=batch.batch['student_top_k_ids'][valid].cpu().numpy()
    w=batch.batch['student_top_k_log_probs'][valid].softmax(-1).cpu().numpy()
    traj=valid.nonzero()[:,0].cpu().numpy()
    batch.meta_info['once_arm']='A'
    out=worker.update_actor(batch)
    a=json.loads((run/'raw.jsonl').read_text().splitlines()[0])
    expected=json.loads((run/'reference.json').read_text())
    for level in ('logit','gradient'):
        assert abs(a[level]['energy']/expected[level]-1)<.002,(a,expected)
    def replicate(seed):
        for arm in ARMS:
            tracemalloc.start()
            start=time.perf_counter()
            groups,tail,fallback=group_positions(ids,w,seed,arm=='C-Similar')
            group_seconds=time.perf_counter()-start
            group_peak=tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            mask=mask_ranks(len(ids),groups,tail,arm,seed)
            sparse=torch.zeros_like(original)
            sparse[valid]=original[valid]*(4*torch.from_numpy(mask).to(original))
            batch.batch['advantages']=sparse
            batch.meta_info['once_arm']=f'{arm}:{seed}'
            stats=group_stats(groups,ids,w,traj)
            with (run/'groups.jsonl').open('a') as f:
                print(json.dumps(dict(arm=arm,seed=seed,group_seconds=group_seconds,
                          traced_group_peak_bytes=group_peak,tail=len(tail),fallback=fallback,**stats)),file=f)
            output=worker.update_actor(batch)
        return output
    for seed in range(FIRST,FIRST+8):
        out=replicate(seed)
    rows=[json.loads(line) for line in (run/'raw.jsonl').read_text().splitlines()[1:]]
    values={arm:[r['gradient']['nmse'] for r in rows if r['label'].split(':')[0]==arm] for arm in ARMS}
    for a,b in [('I','S'),('I','C-Random'),('C-Random','C-Similar')]:
        diff=[x-y for x,y in zip(values[a],values[b])]
        if statistics.stdev(diff)/len(diff)**.5 > .05*statistics.mean(values['I']):
            for seed in range(FIRST+8,FIRST+16):
                out=replicate(seed)
            break
    return out


def geometry(actor, key, values, is_original):
    if is_original:
        actor.once_refs[key]=[v.detach().clone() for v in values]
    sums=torch.zeros(3,device='cuda',dtype=torch.float64)
    for new,ref in zip(values,actor.once_refs[key],strict=True):
        for x,y in zip(new.reshape(-1).split(262144),ref.reshape(-1).split(262144),strict=True):
            x,y=x.double(),y.double()
            sums[0]+=x.dot(x)
            sums[1]+=y.dot(y)
            sums[2]+=x.dot(y)
    dist.all_reduce(sums)
    n,a,d=sums.tolist()
    return dict(energy=n,norm=n**.5,nmse=max(0.,(n+a-2*d)/a),cosine=d/(n*a)**.5)


@torch.no_grad()
def finish(actor,label,directory):
    root=Path(directory)
    original=label=='A'
    assert actor.once_score_diff==0
    layout=actor.once_layout.hexdigest()
    if original:
        actor.common_layout=layout
    assert layout==actor.common_layout
    params=actor.once_params
    g=[p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    result=dict(label=label,logit=geometry(actor,'logit',actor.once_log,original),
                gradient=geometry(actor,'gradient',g,original))
    norm=torch.tensor(result['gradient']['norm'],device='cuda')
    actor.selfrl_move=0.
    if root.name=='base' and (original or int(label.split(':')[1])<FIRST+2):
        native=actor._optimizer_step()
        assert abs(norm.item()-native.item())<.0003
        moves=[p-initial for p,initial in zip(params,actor.once_init)]
        result['update']=geometry(actor,'update',moves,original)
        actor.actor_optimizer.state.clear()
        for p,initial in zip(params,actor.once_init):
            p.copy_(initial)
    if dist.get_rank()==0:
        with (root/'raw.jsonl').open('a') as f:
            print(json.dumps(result,allow_nan=False),file=f)
    return norm
