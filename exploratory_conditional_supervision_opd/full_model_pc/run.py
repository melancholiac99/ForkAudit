"""Recompute small-batch gradients in memory. All test selections freeze on calibration."""
import json
import math
import sys
import time

import numpy as np
import torch

from objectives import CACHE,HERE,GRID,S0,clipped,components,gap,load_model,norm,point,project


def main(stage, net_only=False):
    torch.set_float32_matmul_precision('highest')
    rows=torch.load(CACHE/(stage+'.pt'))
    for r in rows:
        for key in ('old','lp','lq','t','ids'):
            r[key]=r[key].cuda()
        old=r['old']
        r['pairs']=torch.triu((old[:,:,None]-old[:,None,:]).abs()<=math.log(1.10),diagonal=1).nonzero()
        assert len(r['pairs'])>0
        r['e']=gap(project(r['t'].double()-old,old.double()),r)
        r['a']=r['lp'].softmax(-1)*(r['lq']-r['lp'])
        mass,ent,_=components(r['lp'],r['a'])
        r['f']=(mass+ent).float()
    model=load_model(stage)
    params=list(model.parameters())
    gpu_anchor=torch.cuda.mem_get_info()[0]>21*(1<<30)
    anchor=[p.detach().clone() if gpu_anchor else p.detach().cpu() for p in params]
    metadata={}
    phase='initial'
    def grad(kind,batch,look=None):
        start=time.monotonic()
        model.zero_grad(set_to_none=True)
        for k in batch:
            r=rows[k];lp,d=point(model,r)
            if kind in ('A','F','fresh'):
                adv=r['a'] if kind=='A' else r['f']
                if kind=='fresh':
                    adv=lp.detach().softmax(-1)*(r['lq']-lp.detach())
                loss=(lp*adv).sum(-1).mean()
            else:
                error=r['e']
                if kind=='C':
                    error=error-(d.detach() if look is None else look[k])
                loss=(d*error.detach()).mean()
            (loss/len(batch)).backward()
        assert all(p.grad is not None for p in params)
        vec=[p.grad.detach() for p in params]
        model.zero_grad(set_to_none=True)
        length=norm(vec)
        assert math.isfinite(length) and length>0
        for x in vec:
            x.div_(length)
        metadata.setdefault(phase,[]).append(dict(kind=kind,questions=len(batch),norm=length,
            seconds=time.monotonic()-start,tokens=sum(len(rows[k]['prompt'])+23 for k in batch)))
        return vec
    @torch.no_grad()
    def reset():
        for p,b in zip(params,anchor):
            p.copy_(b)
    @torch.no_grad()
    def move(vec,scale):
        sq=0.
        for p,v in zip(params,vec):
            before=p.clone()
            p.add_(v.to(p.device),alpha=S0*scale)
            sq+=float(torch.linalg.vector_norm(p-before))**2
        actual=math.sqrt(sq)
        assert abs(actual-scale*S0)<1e-5
        return actual
    @torch.no_grad()
    def net():
        return math.sqrt(sum(float(torch.linalg.vector_norm(p-b.to(p.device)))**2 for p,b in zip(params,anchor)))
    @torch.no_grad()
    def score(batch):
        vals=[]
        for i in batch:
            r=rows[i];lp,d=point(model,r)
            vals.append([float(((2*r['e']-d)*d).mean())]+[
                float((clipped(lp.double()-r['lp'],r[g])-r[g]).sum(-1).mean()) for g in ('a','f')])
        return vals
    first=list(range(8));second=list(range(8,16));pooled=first+second
    # The normalized projected P is F times the sign of the full-gradient inner product.
    v=grad('A',first)
    stored=[x.cpu() for x in v]
    del v
    v=grad('F',first)
    cosine=sum(float(torch.dot(x.flatten().to(y.device),y.flatten())) for x,y in zip(stored,v))
    del stored,v
    assert cosine>0
    arms=['zero','halfP','halfA','P','PC','PO','AC','AA','fullPC','fullPO','virtual',
          'A1','A2','C1','C2']+[f'{k}/{s}' for k in ['A','C'] for s in GRID[1:]]
    def compose(name):
        reset()
        if name=='zero':
            return 0.
        if '/' in name:
            kind,s=name.split('/')
            return move(grad(kind,pooled),float(s))
        if name in ('A1','A2','C1','C2'):
            return move(grad(name[0],first if name[1]=='1' else second),1.)
        if name in ('halfA','halfP','P'):
            return move(grad('A' if name=='halfA' else 'F',first),1. if name=='P' else .5)
        pred='A' if name in ('AA','AC') else 'F'
        size=1. if name.startswith('full') else .5
        predictor=grad(pred,first)
        length=move(predictor,size)
        if name=='virtual':
            with torch.no_grad():
                look={k:point(model,rows[k])[1] for k in second}
            # Keep the predictor off device during the second backward.
            frozen=[v.cpu() for v in predictor]
            del predictor
            reset()
            correction=grad('C',second,look)
            length=move(frozen,size)
            del frozen
        else:
            del predictor
            kind='fresh' if name=='AA' else 'original' if name in ('PO','fullPO') else 'C'
            correction=grad(kind,second)
        return length+move(correction,.5)
    def evaluate(names,batch,net_target=None):
        out={}
        for name in names:
            length=compose(name)
            displacement=net()
            if net_target is not None:
                factor=net_target/displacement
                with torch.no_grad():
                    for p,b in zip(params,anchor):
                        original=b.to(p.device)
                        p.copy_(original+(p-original)*factor)
                displacement=net()
                assert abs(displacement/net_target-1)<2e-4
            vals=score(batch)
            assert np.isfinite(vals).all()
            out[name]=dict(values=vals,net=displacement,path=length)
            if net_target is not None:
                out[name].update(norm=displacement,factor=factor)
            print(stage,phase,name,flush=True)
        return out
    if net_only:
        cal=json.loads((HERE/(stage+'_calibration.json')).read_text())['cal']
        test=json.loads((HERE/(stage+'_test.json')).read_text())['test']
    else:
        phase='calibration'
        cal=evaluate(arms,range(16,24))
        grid=lambda k:['zero']+[f'{k}/{s}' for s in GRID[1:]]
        mean=lambda k:np.mean(cal[k]['values'],axis=0)
        ref=max(grid('A'),key=lambda k:mean(k)[1])
        floor=mean(ref)[1:]*[.95,.90]
        select={}
        for label in ('A','C'):
            valid=[k for k in grid(label) if (mean(k)[1:]>=floor).all()]
            select[label]=dict(eligible=max(valid,key=lambda k:mean(k)[0]) if valid else None,
                               free=max(grid(label),key=lambda k:mean(k)[0]))
        (HERE/(stage+'_calibration.json')).write_text(json.dumps(dict(cal=cal,selection=select,reference=ref)))
        names=[k for k in arms if '/' not in k]+['A/1.0','C/1.0',ref]
        for choice in select.values():
            names.extend(k for k in choice.values() if k)
        phase='test'
        test=evaluate(dict.fromkeys(names),range(24,48))
        assert np.abs(test['zero']['values']).max()<1e-4
        result=dict(test=test,gradients=metadata,cosine=cosine,parameters=sum(p.numel() for p in params),
                    eligibility=[len(r['pairs']) for r in rows],peak_gpu=torch.cuda.max_memory_allocated(),
                    torch=str(torch.__version__),cuda=str(torch.version.cuda))
        (HERE/(stage+'_test.json')).write_text(json.dumps(result,allow_nan=False))
    phase='net'
    controls=evaluate(['PC','AC','AA','C/1.0','A/1.0','virtual'],range(24,48),cal['PC']['net'])
    drift=np.abs(np.asarray(controls['PC']['values'])-test['PC']['values']).max(axis=0)
    assert (drift < 1e-4).all(), drift
    controls['PC']['replay_max_abs_drift']=drift.tolist()
    (HERE/(stage+'_net.json')).write_text(json.dumps(controls,allow_nan=False))


if __name__=='__main__':
    main(sys.argv[1],net_only=sys.argv[2:]==["--net-only"])
