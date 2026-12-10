"""Real on-policy output-head geometry; the remaining adaptive updates use Grafting."""
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist

samples = []
generator = None


def capture(hidden, mask):
    global generator, samples
    if mask is None:
        return
    if generator is None:
        generator = torch.Generator().manual_seed(73423 + dist.get_rank())
        step=int(os.environ.get('GRAM_RESUME_STEP','0'))
        if step:
            path=Path(os.environ['GRAFT_RUN'])/'head_gradients'/str(step)/f'rng-{dist.get_rank()}.pt'
            generator.set_state(torch.load(path,map_location='cpu',weights_only=True))
    rows = hidden.detach().reshape(-1, hidden.shape[-1])[mask.reshape(-1).bool()].float().cpu()
    assert len(rows)
    samples.append((torch.rand(len(rows), generator=generator, dtype=torch.float64), rows))
    keys, values = (torch.cat(parts) for parts in zip(*samples))
    keep = keys.topk(min(4352, len(keys))).indices
    samples = [(keys[keep], values[keep])]


def match(lp, reference, proposal):
    prob = lp.exp()
    def center(d):
        return d.double() - (prob*d.double()).sum(-1, keepdim=True)
    a, b = center(reference), center(proposal)
    def kl(x):
        return (lp+x).logsumexp(-1).mean().item()
    target = kl(a)
    if target <= 1e-14:
        return 1., target, kl(b)
    dose = math.sqrt(target/max(kl(b), 1e-16))
    for _ in range(32):
        s = lp+dose*b
        z = s.logsumexp(-1)
        actual = z.mean().item()
        if abs(actual-target) <= max(1e-13, target*1e-5):
            return dose,target,actual
        deriv = ((s-z[:,None]).exp()*b).sum(-1).mean().item()
        assert deriv > 0
        dose = min(2*dose,max(.25*dose,dose-(actual-target)/deriv))
    raise RuntimeError('training KL calibration failed')


def replace_head(actor, row, old, step, group):
    from graft import vector
    global samples
    _, shape, param, info = row
    device = param.device
    rank = dist.get_rank()
    keys, values = samples.pop()
    payload = [None]*dist.get_world_size() if rank==0 else None
    dist.gather_object((keys,values),payload,dst=0)
    total = math.prod(shape)
    state = actor.actor_optimizer.state[param]
    # Gather logical head shards by their true flattened coordinates.
    part = (info.intra_param_start_idx,old,vector(state['exp_avg'],info).cpu()) if info.in_shard else None
    index = [None]*dist.get_world_size()
    dist.all_gather_object(index, None if part is None else (part[0],len(old)))
    weights = torch.empty(total) if rank==0 else None
    moment = torch.empty(total) if rank==0 else None
    for src,seg in enumerate(index):
        if seg is None:
            continue
        start,n = seg
        for j in range(0,n,1<<20):
            count = min(n-j,1<<20)
            chunk = torch.empty((2,count),device=device)
            if rank==src:
                chunk[0].copy_(part[1][j:j+count])
                chunk[1].copy_(part[2][j:j+count])
            dist.broadcast(chunk,src)
            if rank==0:
                weights[start+j:start+j+count].copy_(chunk[0])
                moment[start+j:start+j+count].copy_(chunk[1])
    scale_energy = torch.zeros(2,dtype=torch.float64,device=device)
    if info.in_shard:
        m = vector(state['exp_avg'],info)
        v = vector(state['exp_avg_sq'],info)
        b1,b2=group['betas']
        for a,b in zip(m.split(1<<20),v.split(1<<20)):
            scale_energy[0] += a.norm(dtype=torch.float64).square()
            raw = a/(b.sqrt()/math.sqrt(1-b2**step)+group['eps'])
            scale_energy[1] += raw.norm(dtype=torch.float64).square()/(1-b1**step)**2
    dist.all_reduce(scale_energy)
    scale = -group['lr']*(scale_energy[1]/scale_energy[0]).sqrt().item()
    if rank==0:
        torch.set_num_threads(6)
        assert sum(n for item in index if item is not None for _,n in [item])==total
        root = Path(os.environ['GRAFT_RUN'])
        keys,values=(torch.cat(col) for col in zip(*payload))
        ids=keys.topk(min(len(keys),4352)).indices
        held=min(256,max(1,len(ids)//16))
        calibration, x=values[ids[:held]],values[ids[held:]]
        dim=shape[1]
        c=x.double().T@x.double()/len(x)
        batch_gram=c
        gramdir=root/'geometry_states'
        gramdir.mkdir(exist_ok=True)
        if step>1:
            prev=torch.load(gramdir/f'{step-1}.pt',map_location='cpu')
            c=prev['gram'].lerp(c,1-group['betas'][0])
        if (step-1)%5==0:
            ridge=c.diag().mean()
            factor=torch.linalg.cholesky(c+torch.eye(dim,dtype=c.dtype)*ridge)
            inverse=torch.cholesky_inverse(factor).float()*float(ridge)
        else:
            inverse=prev['inverse']
        moment=moment.view(shape)
        weights=weights.view(shape)
        lp=(calibration@weights.T).double().log_softmax(-1)
        ref=(calibration@moment.T)*scale
        proposal=((calibration@inverse)@moment.T)*scale
        dose,target,actual=match(lp,ref,proposal)
        tmp=gramdir/f'{step}.partial'
        torch.save(dict(gram=c,inverse=inverse,batch_gram=batch_gram,beta1=group["betas"][0],step=step),tmp)
        tmp.replace(gramdir/f'{step}.pt')
        with (root/'geometry.jsonl').open('a') as f:
            print(json.dumps(dict(step=step,gram_rows=len(x),calibration_rows=held,dose=dose,target_kl=target,actual_kl=actual)),file=f)
        # Make the row-wise product before streaming it back to physical shards.
        revised=moment@inverse
        revised.mul_(scale*dose)
        weights.mul_(1-group['lr']*group['weight_decay']).add_(revised)
        weights=weights.view(-1)
    movement=torch.zeros(1,dtype=torch.float64,device=device)
    for dest,seg in enumerate(index):
        if seg is None:
            continue
        start,n=seg
        for j in range(0,n,1<<20):
            count=min(n-j,1<<20)
            chunk=torch.empty(count,device=device)
            if rank==0:chunk.copy_(weights[start+j:start+j+count])
            dist.broadcast(chunk,0)
            if rank==dest:
                v=vector(param,info)[j:j+count]
                before=old[j:j+count].to(device)
                movement+=(chunk-before).double().square().sum()-(v-before).double().square().sum()
                v.copy_(chunk)
    dist.all_reduce(movement)
    actor.selfrl_move=math.sqrt(max(0,actor.selfrl_move**2+movement.item()))


@torch.no_grad()
def optimizer_step(actor):
    import graft
    group,=actor.actor_optimizer.param_groups
    row,=(r for r in graft.layout(actor,group) if r[0]=='lm_head.weight')
    _,_,p,info=row
    old=graft.vector(p,info).cpu().clone() if info.in_shard else None
    # Save the gradient after the actor's global clip, before Adam updates its moments.
    next_step = int(actor.actor_optimizer.state.get(p, {}).get('step', 0)) + 1
    directory = Path(os.environ['GRAFT_RUN'])/'head_gradients'/str(next_step)
    directory.mkdir(parents=True, exist_ok=True)
    rng = directory/f'rng-{dist.get_rank()}.pt'
    torch.save(generator.get_state(),rng.with_suffix('.partial'))
    rng.with_suffix('.partial').replace(rng)
    path = directory/f'{dist.get_rank()}.pt'
    tmp = path.with_suffix('.partial')
    count = info.numel_in_shard if info.in_shard else 0
    grad = graft.vector(p.grad,info).detach().cpu().clone() if count else torch.empty(0)
    assert grad.dtype == torch.float32
    torch.save(dict(step=next_step,shape=row[1],start=info.intra_param_start_idx if count else 0,
                    gradient=grad),tmp)
    tmp.replace(path)
    del grad
    graft.MARKS=set()
    graft.optimizer_step(actor)
    step=int(actor.actor_optimizer.state[p]['step'])
    replace_head(actor,row,old,step,group)
