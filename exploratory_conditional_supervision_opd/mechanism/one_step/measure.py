import hashlib
import json
from pathlib import Path
import torch
import torch.distributed as dist


def before(actor,arm):
    opt=actor.actor_optimizer
    assert not opt.state and type(opt).__name__=='AdamW', (type(opt),len(opt.state))
    if arm=='A':
        actor.once_params=[p for group in opt.param_groups for p in group['params'] if p.requires_grad]
        actor.once_init=[p.detach().clone() for p in actor.once_params]
        assert all(p.dtype==torch.float32 for p in actor.once_params)
        actor.once_refs={}
        actor.once_rng=(torch.get_rng_state(),torch.cuda.get_rng_state())
    for p,init in zip(actor.once_params,actor.once_init):
        assert torch.equal(p,init)
    torch.set_rng_state(actor.once_rng[0])
    torch.cuda.set_rng_state(actor.once_rng[1])
    actor.once_log=[]
    actor.once_layout=hashlib.sha256()
    actor.once_score_diff=0.


def logits(actor,lp,loss,inputs):
    mask=inputs['response_mask'].bool()
    # Actual reduced loss derivative before native backward, including FSDP averaging.
    coeff=torch.autograd.grad(loss,lp,retain_graph=True)[0].detach()[mask].double()/dist.get_world_size()
    original=inputs['student_top_k_log_probs'][mask]
    actor.once_score_diff=max(actor.once_score_diff,(lp.detach()[mask]-original).abs().max().item())
    actor.once_layout.update(inputs['input_ids'].detach().contiguous().cpu().numpy().tobytes())
    actor.once_layout.update(mask.cpu().contiguous().numpy().tobytes())
    prob=lp.detach()[mask].double().exp()
    mu=coeff.sum(-1,keepdim=True)
    tail=inputs['once_tail'][mask].double().unsqueeze(-1)
    actor.once_log.append(torch.cat((coeff-prob*mu,-tail*mu),-1).flatten())


@torch.no_grad()
def finish(actor,arm,run):
    params=actor.once_params
    assert all(p.grad is not None for p in params if p.numel())
    grad=[p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]
    native_norm=actor._optimizer_step()
    # Direct subtraction of actual stored post-step and pre-step parameters.
    moves=[p.detach()-initial for p,initial in zip(params,actor.once_init)]
    values={'logit':actor.once_log,'gradient':grad,'update':moves}
    result={}
    for layer,vec in values.items():
        previous=actor.once_refs.setdefault(layer,{})
        labels=list(previous)+[arm]
        gram=torch.zeros(len(labels),device='cuda',dtype=torch.float64)
        for idx,v in enumerate(vec):
            flat=v.reshape(-1)
            for start in range(0,len(flat),262144):
                sl=slice(start,start+262144)
                x=flat[sl].double()
                for j,key in enumerate(previous):
                    y=previous[key][idx].reshape(-1)[sl].to(x)
                    gram[j]+=torch.dot(x,y)
                gram[-1]+=torch.dot(x,x)
        dist.all_reduce(gram)
        assert gram.isfinite().all()
        result[layer]=dict(zip(labels,gram.tolist()))
        if arm!='E':
            if arm=='C' and layer!='logit':
                path=Path(run)/f'temp-{layer}-rank{dist.get_rank()}.pt'
                torch.save([v.cpu() for v in vec],path)
                previous[arm]=torch.load(path,mmap=True,map_location='cpu')
            else:
                previous[arm]=vec
    assert abs(result['gradient'][arm]**.5-native_norm.item()) <= 1e-4*(1+native_norm.item())
    assert abs(result['update'][arm]**.5-actor.selfrl_move)<1e-8
    layout=actor.once_layout.hexdigest()
    if arm=='A':
        actor.once_layout_expected=layout
    assert layout==actor.once_layout_expected
    diff=torch.tensor(actor.once_score_diff,device='cuda')
    dist.all_reduce(diff,op=dist.ReduceOp.MAX)
    if dist.get_rank()==0:
        with Path(run,'gram.jsonl').open('a') as f:
            f.write(json.dumps(dict(arm=arm,gram=result,max_head_logp_difference=diff.item(),adam={k:list(v) if k=="betas" else float(v) for k,v in actor.actor_optimizer.param_groups[0].items()
                        if k in ('lr','betas','eps','weight_decay')},grad_clip=actor.config.grad_clip))+'\n')
    actor.actor_optimizer.state.clear()
    for p,initial in zip(params,actor.once_init):
        p.copy_(initial)
    return native_norm
