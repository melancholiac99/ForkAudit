"""Called after native unscale/clip; one FP32 EMA, no per-coordinate v."""
import os
import torch
import torch.distributed as dist

@torch.no_grad()
def optimizer_step(actor):
    opt=actor.actor_optimizer
    assert len(opt.param_groups)==1
    group=opt.param_groups[0]
    beta=group['betas'][0]
    gain=float(os.environ['OPD_FIXED_MOMENTUM_LR'])
    sq=torch.zeros((),dtype=torch.float64,device=group['params'][0].device)
    for p in group['params']:
        assert p.dtype==torch.float32 and p.grad is not None
        state=opt.state[p]
        if not state:
            state.update(step=0,exp_avg=torch.zeros_like(p))
        assert set(state)=={'exp_avg','step'}
        state['step']+=1
        m=state['exp_avg'].lerp_(p.grad,1-beta)
        for v,a in zip(p.flatten().split(1<<20),m.flatten().split(1<<20),strict=True):
            old=v.clone()
            v.mul_(1-group['lr']*group['weight_decay']).add_(a,alpha=-gain/(1-beta**state['step']))
            sq+=(v.double()-old).square().sum()
    dist.all_reduce(sq)
    actor.selfrl_move=sq.sqrt().item()
