import argparse
import json
import os
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.autograd import forward_ad
from torch.func import functional_call
from transformers import AutoModelForCausalLM

from data import CACHE, EXP, HERE, MODEL, load, save


def setup():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.float32,attn_implementation='eager').cuda().eval()
    return model


def kw(x,end):
    tok=x['tok'][:end].cuda()[None]
    n=tok.shape[1]
    return dict(input_ids=tok,position_ids=torch.arange(n,device='cuda')[None],use_cache=False,
                attention_mask=torch.full((1,1,n,n),torch.finfo(torch.float32).min,device='cuda').triu_(1))


def accumulate(model,x,t=None):
    model.model.train()
    model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    take=slice(None) if t is None else slice(t,t+1)
    rows=x['pred'][take].cuda()
    h=model.model(**kw(x,int(rows[-1])+1))[0][0,rows]
    w=model.lm_head.weight
    dh=torch.empty_like(h)
    if w.grad is None:w.grad=torch.zeros_like(w)
    max_gap=0.
    with torch.no_grad():
        for j in range(0,len(rows),64):
            sl=slice(j,j+64)
            ids=x['ids'][take][sl].cuda()
            a=x['c'][take][sl].cuda()*x['coeff']
            lp=(h[sl]@w.T).log_softmax(-1)
            max_gap=max(max_gap,(lp.gather(1,ids)-x['lp'][take][sl].cuda()).abs().max().item())
            dl=lp.exp()*(-a.sum(-1,keepdim=True))
            dl.scatter_add_(1,ids,a)
            dh[sl]=dl@w
            w.grad.addmm_(dl.T,h[sl])
    h.backward(dh)
    model.model.eval()
    model.model.gradient_checkpointing_disable()
    return max_gap


def norm(g):
    return sum(x.norm(dtype=torch.float64).square() for x in g.values()).sqrt().item()


def collect(model):
    g={}
    for k,p in model.named_parameters():
        assert p.grad is not None
        g[k]=p.grad.detach()
        p.grad=None
    return g


def total():
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    start=time.monotonic()
    model=setup(); data=load(); gap=0.
    for x in data[rank::dist.get_world_size()]:
        gap=max(gap,accumulate(model,x))
    g=collect(model)
    for v in g.values():dist.all_reduce(v)
    m=torch.tensor(gap,device='cuda');dist.all_reduce(m,op=dist.ReduceOp.MAX)
    if not rank:
        n=norm(g)
        native=json.loads((EXP/'mechanism/one_step/results.json').read_text())
        ref=next(r['gram']['gradient']['C']**.5 for r in native['raw'] if r['arm']=='C')
        print('norm and native',n,ref,flush=True)
        assert abs(n/ref-1)<.04
        path=CACHE/'full.pt'
        torch.save({k:v.cpu() for k,v in g.items()},path.with_suffix('.partial'))
        path.with_suffix('.partial').replace(path)
        save(HERE/'full.json',dict(norm=n,native_norm=ref,max_logp_difference=m.item(),
             seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated()))
    dist.barrier();dist.destroy_process_group()


def getgrad(model,x,t=None):
    model.zero_grad(set_to_none=True)
    accumulate(model,x,t)
    return collect(model)


def rawscore(model,params,x,rows,ids):
    body={k[6:]:v for k,v in params.items() if k.startswith('model.')}
    h=functional_call(model.model,body,(),kw(x,int(rows.max())+1))[0][0,rows]
    head=params['lm_head.weight']
    return ((head[ids[:,0]]-head[ids[:,1]])*h).sum(-1)


@torch.no_grad()
def first_step(params,g):
    # Apply the real optimizer to disjoint flat chunks to bound transient moment memory.
    # One native global clip coefficient precedes the independent coordinatewise update.
    clip=min(1.,1./(norm(g)+1.e-6))
    updated={}
    for k,p in params.items():
        v=p.detach().clone()
        for chunk,grad in zip(v.flatten().split(1024*1024),g[k].flatten().split(1024*1024),strict=True):
            chunk.grad=grad.mul(-clip)
            opt=torch.optim.AdamW([chunk],lr=1e-6,betas=(.9,.999),eps=1e-8,weight_decay=.01,foreach=False)
            opt.step()
            chunk.grad=None
        updated[k]=v
    return updated


@torch.no_grad()
def effect(model,x,targets,g,updated=None):
    params=dict(model.named_parameters())
    t=torch.as_tensor(targets[:,1],device='cuda',dtype=torch.long)
    rows=x['pred'].cuda()[t]
    ids=torch.as_tensor(targets[:,2:4],device='cuda',dtype=torch.long)
    with forward_ad.dual_level():
        dual={k:forward_ad.make_dual(p,g[k]) for k,p in params.items()}
        z,j=forward_ad.unpack_dual(rawscore(model,dual,x,rows,ids))
        initial=z.detach().clone();derivative=j.detach().clone()
    del dual
    if updated is None:
        updated=first_step(params,g)
    # Match both primal calls, including precision. Recompute the ordinary initial
    # margin to independently check the primal returned by dual propagation.
    torch.set_float32_matmul_precision("highest")
    before=rawscore(model,params,x,rows,ids)
    after=rawscore(model,updated,x,rows,ids)
    torch.set_float32_matmul_precision('highest')
    assert (before-initial).abs().max()<.002
    return torch.stack([derivative,after-before],dim=1).cpu().numpy()


if __name__=='__main__':total()
