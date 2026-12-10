"""Measure questionwise token-row gradients on the archived on-policy replay."""
import json
import sys
from pathlib import Path

from dose import budgets

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "delayed_feedback"))
from frozen_step import CACHE, BASE, directions, hidden, length, load_net, read_grad, reset, rows, snapshots
from measure import ROOT, dump, objective

HEAD = "lm_head.weight"
SELECTION = HERE.parent / "delayed_feedback" / "selection.json"


def rownorm(x):
    return torch.linalg.vector_norm(x, dim=1, dtype=torch.float64)


@torch.inference_mode()
def measure(model, data, ss, meta, clip):
    count = torch.zeros(model.config.vocab_size, dtype=torch.long)
    cover = torch.zeros((2, len(count)), dtype=torch.long)
    positions = sum(len(r["answer"]) for r in data[:64])
    for i in range(64):
        _, ix, _ = torch.load(CACHE / f"features-{i}.pt")
        n = torch.bincount(ix.flatten(), minlength=len(count))
        count += n
        cover[i//32] += n.gt(0)
    ids = ((cover.sum(0) >= 4) & (cover.min(0).values > 0)).nonzero().flatten().cuda()
    w = model.lm_head.weight
    sums = torch.zeros((2,len(ids),w.shape[1]), device=w.device)
    energy = torch.zeros(len(ids), dtype=torch.float64, device=w.device)
    idxmap = torch.full((len(count),), -1, device=w.device)
    idxmap[ids] = torch.arange(len(ids), device=w.device)
    for i in range(64):
        h = hidden(model, data[i])
        p, ix, adv = torch.load(CACHE / f"features-{i}.pt")
        qgrad = torch.zeros_like(sums[0])
        for start in range(0,len(h),64):
            sl = slice(start,start+64)
            x = h[sl]
            scores = model.lm_head(x).log_softmax(-1)
            ix0 = ix[sl].cuda()
            torch.testing.assert_close(scores.gather(1,ix0).cpu(),p[sl],atol=3e-5,rtol=3e-5)
            a = adv[sl].cuda()
            delta = -scores[:,ids].exp() * a.sum(1).float()[:,None]
            loc = idxmap[ix0]
            t,j = (loc>=0).nonzero(as_tuple=True)
            delta[t,loc[t,j]] += a[t,j].float()
            qgrad.addmm_(delta.T.contiguous(),x, alpha=1/positions)
        energy += rownorm(qgrad).square()
        sums[i//32] += qgrad
    native = read_grad('B',HEAD)
    checks = {}
    for key,est in [('B',sums.sum(0)),('X',sums[0]),('Y',sums[1])]:
        ref = native[ids] if key=='B' else read_grad(key,HEAD)[ids] * (sum(len(r['answer']) for r in data[(0 if key=='X' else 32):(32 if key=='X' else 64)])/positions)
        checks[key] = length(est-ref)/length(ref)
        assert checks[key]<0.001, checks
    cosine = (sums[0].double()*sums[1]).sum(1)/(rownorm(sums[0])*rownorm(sums[1])).clamp_min(1e-40)
    oldm = ss[3].get_parameter(HEAD).cuda()
    b1,b2 = meta['betas']
    m = oldm.lerp(-clip*native,1-b1)
    v = ss[4].get_parameter(HEAD).cuda().mul(b2).addcmul_(native,native,value=(1-b2)*clip**2)
    dg,da,r = directions(m,v,26,meta)
    arrays = dict(ids=ids.cpu(),count=count,cover=cover,energy=energy.cpu(),cosine=cosine.cpu(),
                  budget=rownorm(dg).cpu()*r,old_norm=rownorm(oldm).cpu(),current_norm=rownorm(native).cpu())
    np.savez_compressed(HERE/'rows.npz',**{k:np.asarray(v) for k,v in arrays.items()})
    dump(HERE/'checks.json',dict(positions=positions,gradient_relative_errors=checks))
    return dg*r,da*r


def match(z):
    ids=z['ids']
    count=z['count'][ids]
    cov=z['cover'].sum(0)[ids]
    energy=z['energy']
    sizes=z['budget'][ids]
    co=z['cosine']
    used=np.zeros(len(ids),dtype=bool)
    triples=[]
    for i in np.argsort(-sizes,kind='stable'):
        if used[i]:
            continue
        dist=np.abs(sizes-sizes[i])
        valid=(~used) & (dist>0)
        for x in (count,cov,energy):
            valid &= (x>=x[i]/2) & (x<=x[i]*2)
        far=np.flatnonzero(valid & (np.abs(co-co[i])>=.2))
        near=np.flatnonzero(valid & (np.abs(co-co[i])<=.05))
        for j in far[np.argsort(-dist[far],kind='stable')]:
            ok=near[((sizes[near]-sizes[i])*(sizes[j]-sizes[i])>0) & (dist[near]>=dist[j]/1.25) & (dist[near]<=dist[j]*1.25)]
            if len(ok):
                k=ok[np.argmin(np.abs(dist[ok]-dist[j]))]
                triples.append([int(ids[t]) for t in (i,j,k)])
                used[[i,j,k]]=True
                break
    return triples


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    data=rows('B')+rows('cal')
    assert len({r['qid'] for r in data})==96
    ss=snapshots(25,'cuda')
    meta=json.loads((ROOT/'formal/snapshots/25/0.json').read_text())
    clip=json.loads(SELECTION.read_text())['clip_factors'][2]
    model=load_net(BASE,'cuda')
    reset(model,ss[0])
    if "--replay-budgets" in sys.argv:
        native = read_grad('B', HEAD)
        b1,b2=meta['betas']
        m=ss[3].get_parameter(HEAD).cuda().lerp(-clip*native,1-b1)
        v=ss[4].get_parameter(HEAD).cuda().mul(b2).addcmul_(native,native,value=(1-b2)*clip**2)
        dg,da,r=directions(m,v,26,meta)
        graft,adam=dg*r,da*r
        del dg,da,m,v,native
    else:
        graft,adam=measure(model,data,ss,meta,clip)
    z=np.load(HERE/'rows.npz')
    triples=match(z)
    dump(HERE/'pairs.json',triples)
    print('Matched triples',len(triples),flush=True)
    b1,b2=meta['betas']
    for n,p in model.named_parameters():
        grad=-clip*read_grad('B',n)
        m=ss[3].get_parameter(n).cuda().lerp(grad,1-b1)
        v=ss[4].get_parameter(n).cuda().mul(b2).addcmul_(grad,grad,value=1-b2)
        d,_,r=directions(m,v,26,meta)
        p.copy_(ss[0].get_parameter(n).cuda()*(1-meta['lr']*meta['wd']))
        if r:
            p.add_(d,alpha=r/length(d))
    panel=[]
    for i in range(64,96):
        panel.append((hidden(model,data[i]),*torch.load(CACHE/f'features-{i}.pt')))
    head=model.lm_head.weight
    origin=ss[0].get_parameter(HEAD).cuda()*(1-meta['lr']*meta['wd'])
    sizes=rownorm(graft)
    adam_size=rownorm(adam)
    arms={}
    for arm in ['graft','adam','row','far','near','dose_far','dose_near','frequency','history','current','diagonal']:
        target=sizes.clone()
        if arm in ['far','near'] and triples:
            ix=torch.tensor(triples,device='cuda')
            a=ix[:,0]
            b=ix[:,1 if arm=='far' else 2]
            target[a],target[b]=sizes[b],sizes[a]
        if arm.startswith('dose_'):
            target=budgets(sizes, triples, arm[5:])
        if arm=='frequency':
            target=torch.tensor(z['count'],device='cuda',dtype=torch.float64).sqrt()
            target[adam_size==0]=0
            target*=sizes.norm()/target.norm()
        if arm in ('history','current','diagonal'):
            ids=torch.tensor(z['ids'],device='cuda')
            if arm=='diagonal':
                profile=torch.tensor(z['energy'],device='cuda').sqrt()
            else:
                key='old_norm' if arm=='history' else 'current_norm'
                profile=torch.tensor(z[key][z['ids']],device='cuda')
            target[ids]=profile*(sizes[ids].norm()/profile.norm())
        if arm=='adam':
            target=adam_size
        ratio=(target/adam_size.masked_fill(adam_size==0,1)).float()
        d=graft if arm=='graft' else adam*ratio[:,None]
        assert abs(length(d)/length(graft)-1)<1e-5
        if arm!='graft':
            torch.add(origin,d,out=head)
        gains=[]
        for h,p,ids,adv in panel:
            shift=(model.lm_head(h).log_softmax(-1).gather(1,ids.cuda()).cpu()-p).double()
            gains.append((objective(shift,adv)-adv).sum(1).mean().item())
        arms[arm]=dict(gains=gains,budget_change_energy=float((target-sizes).square().sum()/sizes.square().sum()))
        print(arm,np.mean(gains),flush=True)
    reference=json.loads((HERE.parent/'delayed_feedback/receipts.json').read_text())
    np.testing.assert_allclose(arms['graft']['gains'][16:],reference['arms']['graft']['finite'],atol=1e-6,rtol=1e-4)
    dump(HERE/'finite.json',dict(qids=[r['qid'] for r in data[64:]],arms=arms))


if __name__=='__main__':
    run()
