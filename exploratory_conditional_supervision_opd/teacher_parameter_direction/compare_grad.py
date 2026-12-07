import hashlib,json
from pathlib import Path
import torch
import torch.distributed as dist
from functional import components
from historical import attach
from measure import before as native_before, logits as native_logits

WORK=Path('/dev/shm/opd-param-direction')
def drive(worker,batch,directory):
    valid=batch.batch['response_mask'].bool()
    a=batch.batch['advantages']
    lp=batch.batch['student_top_k_log_probs'][valid]
    w=lp.double().softmax(-1)
    for label in ('A','F','R','teacher_F','teacher_R','random_F','random_R'):
        if '_' in label:
            kind,arm=label.split('_')
            d=torch.cat([torch.load(WORK/f'pred-{i}.pt',map_location='cpu')[kind] for i in range(len(valid))])
            source=w*d.to(w)
        else:
            arm=label
            source=a[valid].double()
        m,e,r=components(lp,source)
        signal={'A':source,'F':m+e,'R':source-e}[arm]
        value=torch.zeros_like(a)
        value[valid]=signal.to(a)
        batch.batch['advantages']=value
        batch.meta_info['once_arm']=label
        out=worker.update_actor(batch)
    return out

def before(actor,label):
    native_before(actor,label)
    actor.direction_dot=torch.zeros((),device='cuda',dtype=torch.double)
    if label=='A':
        b=torch.load(WORK/'batch.pt',map_location='cpu')
        actor.direction_rows={hashlib.sha256(row.numpy().tobytes()).digest():i for i,row in enumerate(b['input_ids'])}
        assert len(actor.direction_rows)==64

def logits(actor,lp,loss,inputs):
    native_logits(actor,lp,loss,inputs)
    coeff=torch.autograd.grad(loss,lp,retain_graph=True)[0].detach()
    for ids,mask,grad in zip(inputs['input_ids'],inputs['response_mask'].bool(),coeff,strict=True):
        idx=actor.direction_rows[hashlib.sha256(ids.detach().cpu().numpy().tobytes()).digest()]
        tangent=torch.load(WORK/f'pred-{idx}.pt',map_location='cpu')['teacher'].to(actor.direction_dot)
        actor.direction_dot-=(grad[mask].double()*tangent).sum()/dist.get_world_size()

@torch.no_grad()
def finish(actor, label, directory):
    assert actor.once_score_diff == 0
    layout = actor.once_layout.hexdigest()
    if label == 'A':
        actor.reference_layout = layout
    assert layout == actor.reference_layout
    params = [p.grad.detach() for p in actor.once_params if p.numel()]
    refs = actor.once_refs
    labels = list(refs)
    sums = torch.zeros(1 + 2 * len(labels), device='cuda', dtype=torch.float64)
    for i, grad in enumerate(params):
        for offset in range(0, grad.numel(), 262144):
            sl = slice(offset, offset + 262144)
            current = grad.reshape(-1)[sl].double()
            sums[0] += current.dot(current)
            for j, name in enumerate(labels):
                prev = refs[name][i].reshape(-1)[sl].to(current)
                sums[1+2*j] += current.dot(prev)
                diff = current - prev
                sums[2+2*j] += diff.dot(diff)
    dist.all_reduce(sums)
    assert sums.isfinite().all()
    if label in ('A','F','R','teacher_F','random_F'):
        refs[label] = [g.to('cpu', copy=True) for g in params]
    dist.all_reduce(actor.direction_dot)
    if label in ('teacher_R','random_R'):
        del refs[label.split('_')[0]+'_F']
    if dist.get_rank() == 0:
        row = dict(label=label, ascent_dot_endpoint_jvp=actor.direction_dot.item(), norm2=sums[0].item(), pairs={
            name:dict(dot=sums[1+2*j].item(), distance2=sums[2+2*j].item())
            for j,name in enumerate(labels)})
        with Path(directory, 'pairs.jsonl').open('a') as f:
            print(json.dumps(row, allow_nan=False), file=f)
    actor.selfrl_move = 0.
    return sums[0].sqrt().float()
