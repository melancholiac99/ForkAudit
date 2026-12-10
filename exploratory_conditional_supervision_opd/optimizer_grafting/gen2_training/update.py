"""Normalized block fusion with optional matched temporal budget transfer."""
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from graft import CHUNK, layout, vector
from gen2_geometry import transfers


@torch.no_grad()
def optimizer_step(actor):
    opt = actor.actor_optimizer
    group, = opt.param_groups
    assert isinstance(opt, torch.optim.AdamW)
    rows = layout(actor, group)
    old = {id(p): p.detach().cpu().clone() for p in group['params']}
    device = group['params'][0].device
    history = torch.zeros((len(rows), 3), dtype=torch.float64, device=device)
    for i, (_, _, p, info) in enumerate(rows):
        if not info.in_shard or not opt.state.get(p):
            continue
        g, m = vector(p.grad, info), vector(opt.state[p]['exp_avg'], info)
        for x, y in zip(g.split(CHUNK), m.split(CHUNK)):
            x, y = x.double(), y.double()
            history[i, 0] += x.dot(y)
            history[i, 1] += x.dot(x)
            history[i, 2] += y.dot(y)
    dist.all_reduce(history)
    opt.step()
    steps = {int(opt.state[p]['step']) for p in group['params']}
    assert len(steps) == 1
    step = steps.pop()
    b1, b2 = group['betas']
    lr, eps = group['lr'], group['eps']
    corr = math.sqrt(1 - b2**step)
    def adaptive(m, v):
        return m / (v.sqrt().div_(corr).add_(eps))
    norms = torch.zeros_like(history)
    for i, (_, _, p, info) in enumerate(rows):
        if not info.in_shard:
            continue
        state = opt.state[p]
        m, v = vector(state['exp_avg'], info), vector(state['exp_avg_sq'], info)
        for x, y in zip(m.split(CHUNK), v.split(CHUNK)):
            a, x = adaptive(x,y).double(), x.double()
            norms[i, 0] += x.dot(x)
            norms[i, 1] += a.dot(a)
            norms[i, 2] += x.dot(a)
    dist.all_reduce(norms)
    stats, coeff = {}, {}
    for (name, shape, _, _), (mm, aa, ma), (gm, gg, hh) in zip(rows, norms.tolist(), history.tolist()):
        radius = lr * math.sqrt(aa) / (1-b1**step)
        stats[name] = dict(shape=shape, r=radius, time=gm/math.sqrt(gg*hh) if gg*hh else 0.)
        if radius and mm:
            unit = math.sqrt(.625 + .375 * ma / math.sqrt(mm*aa))
            coeff[name] = (.75*radius/(unit*math.sqrt(mm)), .25*radius/(unit*math.sqrt(aa)))
        else:
            coeff[name] = (0., 0.)
    factors = transfers(stats, 'time', int(os.environ['OPD_GEN2_ARM']=='budget'))
    expected = sum(s['r']**2 for s in stats.values())
    allocated = sum((s['r']*factors[n])**2 for n,s in stats.items())
    assert math.isclose(expected, allocated, rel_tol=1e-10)
    energy = torch.zeros(2, device=device, dtype=torch.float64)
    for name, _, p, info in rows:
        if not info.in_shard:
            continue
        state = opt.state[p]
        m, v = vector(state['exp_avg'],info), vector(state['exp_avg_sq'],info)
        previous, dest = vector(old[id(p)],info), vector(p,info)
        fm, fa = coeff[name]
        for x, y, before, after in zip(m.split(CHUNK),v.split(CHUNK),previous.split(CHUNK),dest.split(CHUNK)):
            before = before.to(device)
            update = x.mul(fm).add_(adaptive(x,y),alpha=fa).mul_(factors[name])
            after.copy_(before).mul_(1-lr*group['weight_decay']).sub_(update)
            energy[0] += (after-before).norm(dtype=torch.float64).square()
            energy[1] += update.norm(dtype=torch.float64).square()
    dist.all_reduce(energy)
    actor.selfrl_move = energy[0].sqrt().item()
    assert math.isclose(energy[1].item(), expected, rel_tol=2e-6)
    if dist.get_rank()==0:
        path = Path(os.environ['GRAFT_RUN'])/'updates.jsonl'
        with path.open('a') as f:
            print(json.dumps(dict(step=step, blocks=len(rows), changed=sum(v!=1 for v in factors.values()),
                                  radius=math.sqrt(expected), motion=actor.selfrl_move)),file=f)
