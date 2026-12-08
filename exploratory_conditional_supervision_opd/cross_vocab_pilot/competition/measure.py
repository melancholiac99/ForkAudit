"""Reproduce the archived displacement and repeat it on two disjoint frozen batches."""
import argparse
import gc
import math
from collections import defaultdict
import numpy as np
import torch
from safetensors import safe_open
from panel import ARMS,HERE,VOL,OLD,STUDENT,read,save,digest
from common import model,padded
from score_step import unit_scores
from run_step import BLOCK,available_device,first_step_delta
from student_eval import student_margins


@torch.inference_mode()
def panel_margins(net,d,device,check=False):
    byq=defaultdict(list)
    for h,z in enumerate(d['cases']):byq[z['i']].append((h,z))
    out=[None]*len(d['cases']);logp_error=[];rankmax=0
    for i,items in byq.items():
        r=d['traj'][i];end=max(z['j'] for h,z in items)
        seq=r['sp']+r['sr'][:end]
        hs=net.model(torch.tensor([seq],device=device),use_cache=False).last_hidden_state[0]
        for j in range(0,len(items),24):
            sub=items[j:j+24]
            pos=[len(r['sp'])+z['j']-1 for h,z in sub]
            a,b=[[z[k][0] for h,z in sub] for k in ('a','b')]
            if check:
                lp=net.lm_head(hs[pos]).log_softmax(-1)
                lp_a=lp[range(len(a)),a];lp_b=lp[range(len(b)),b]
                for k,values in [('a',lp_a),('b',lp_b)]:
                    rankmax=max(rankmax,int((lp>values[:,None]).sum(-1).max())+1)
                    logp_error.extend(abs(v-z[k][3]) for v,(h,z) in zip(values.tolist(),sub))
            # Difference of logits exactly cancels the full student log normalizer.
            # Use identical arithmetic for Base and displaced evaluations.
            w=net.lm_head.weight
            margins=((w[a]-w[b])*hs[pos]).sum(-1)
            if check:assert (margins-(lp_a-lp_b)).abs().max().item()<.0001
            for (h,z),v in zip(sub,margins.tolist()):out[h]=v
    assert all(math.isfinite(v) for v in out)
    return out,dict(peak_logp_error=max(logp_error,default=0),max_rank=rankmax)


def accumulate(net,rows,targets,arm,device,weight=1.):
    n=sum(z['kind']==arm for row in rows for z in row['units'])
    for row,qs in zip(rows,targets,strict=True):
        sub=[(z,q) for z,q in zip(row['units'],qs,strict=True) if z['kind']==arm]
        lp=unit_scores(net,dict(row,units=[z for z,q in sub]),'S',device)
        q=torch.tensor([q for z,q in sub],device=device)
        lengths=torch.tensor([z['e']-z['s'] for z,q in sub],device=device)
        loss=(-(((q-lp.detach())/lengths)*lp).sum()/n)*weight
        loss.backward()


def blocks(net,device,book):
    for name,p in net.named_parameters():
        w=book.get_tensor(name).view(-1)
        for start in range(0,p.numel(),BLOCK):
            ix=slice(start,start+BLOCK)
            yield p.view(-1)[ix],w[ix].to(device=device,dtype=torch.float32),p.grad.view(-1)[ix] if p.grad is not None else None


@torch.no_grad()
def reset(net,device):
    net.zero_grad(set_to_none=True)
    with safe_open(str(STUDENT/'model.safetensors'),framework='pt',device='cpu') as book:
        for p,w,g in blocks(net,device,book):p.copy_(w)


@torch.no_grad()
def apply(net,device,clip,scale):
    norm=torch.zeros((),dtype=torch.float64,device=device)
    with safe_open(str(STUDENT/'model.safetensors'),framework='pt',device='cpu') as book:
        for p,w,g in blocks(net,device,book):
            raw=(w+first_step_delta(w,g,clip))-w
            p.copy_(w+scale*raw)
            norm+=(p-w).double().square().sum()
    return math.sqrt(norm.item())


def grad_norm(net):
    total=torch.zeros((),dtype=torch.float64,device=next(net.parameters()).device)
    for p in net.parameters():
        for g in p.grad.view(-1).split(BLOCK):total+=g.double().square().sum()
    return total.sqrt().item()


def run(batch,device):
    if device=='auto':device=available_device()
    d=read(VOL/'design.json');t=read(VOL/'phi.json')
    assert digest(VOL/'design.json')==read(HERE/'manifest.json')['design']==t['design']
    print('batch',batch,device,flush=True)
    net=model(STUDENT,device,torch.float32)
    cache=VOL/'checked_base.json'
    prior=read(cache) if cache.exists() else {}
    if prior.get('device')==device and prior.get('design')==t['design']:
        base,receipt=prior['base'],prior['receipt']
    else:
        base,receipt=panel_margins(net,d,device,True)
        save(cache,dict(device=device,design=t['design'],base=base,receipt=receipt))
    assert receipt['peak_logp_error']<.003 and receipt['max_rank']<=16,receipt
    old=read(OLD/'updates.json');probe=read(OLD/'design.json')['pairs'][:4]
    result=dict(batch=batch,device=device,checks=receipt,base=base,arms={},design=t['design'],phi=digest(VOL/'phi.json'))
    if batch==0:
        result['old_base_error']=max(abs(x-y) for x,y in zip(student_margins(net,probe,device),old['base'][:4]))
        assert result['old_base_error']<.001
    for arm in ARMS:
        reset(net,device)
        for part in (ARMS[:2] if arm=='Combined' else (arm,)):
            accumulate(net,d['train'][batch],t['train'][batch],part,device,.5 if arm=='Combined' else 1.)
        norm=grad_norm(net);clip=min(1.,1./(norm+1e-6))
        raw=apply(net,device,clip,1.)
        if arm=='Strict':target=raw
        step=raw if arm=='Strict' else apply(net,device,clip,target/raw)
        net.zero_grad(set_to_none=True)
        assert abs(step/target-1)<.0015
        stats=dict(gradient=norm,raw_norm=raw,matched_norm=step)
        if batch==0:
            v=student_margins(net,probe,device)
            stats['old_margin_error']=max(abs(x-y) for x,y in zip(v,old['arms'][arm]['matched'][:4]))
            stats['relative_norm_error']=abs(step/old['arms'][arm]['matched_displacement']-1)
            assert stats['old_margin_error']<.001 and stats['relative_norm_error']<.002,stats
        stats['margins']=panel_margins(net,d,device)[0]
        result['arms'][arm]=stats
        print('evaluated',batch,arm,step,flush=True)
    save(VOL/f'batch{batch}.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('batch',type=int,choices=[0,1,2]);p.add_argument('--device',default='auto')
    args=p.parse_args();torch.set_float32_matmul_precision('highest');run(args.batch,args.device)
