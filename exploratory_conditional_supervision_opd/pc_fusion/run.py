"""Fixed first ordinary A; exact, path-matched second updates in all parameters."""
import json
import math
import sys
import numpy as np
import torch
from fresh import CACHE,FRESH,HERE,PREVIOUS,load_model
from objectives import GRID,S0,clipped,components,gap,norm,point,project

WEIGHTS=(0.,.125,.25,.5,.75,1.)


def key(kind,w):
    return 'AA' if w==0 else f'{kind}/{w:g}'


def select(cal,reference):
    m={k:np.mean(v['values'],axis=0) for k,v in cal.items()}
    out={}
    for kind in ('original','residual'):
        keys=[key(kind,w) for w in WEIGHTS]
        if reference:
            base=m[reference][1:]
            keys=[k for k in keys if (base>0).all() and (m[k][1:]>=base*[.95,.9]).all()]
        out[kind]=max(keys,key=lambda k:m[k][0]) if keys else None
    return out


def metrics(rows):
    for r in rows:
        for name in ('old','lp','lq','ids','t'):
            r[name]=r[name].cuda()
        old=r['old']
        r['pairs']=torch.triu((old[:,:,None]-old[:,None,:]).abs()<=math.log(1.10),diagonal=1).nonzero()
        assert len(r['pairs'])>0
        r['e']=gap(project(r['t'].double()-old,old.double()),r)
        r['a']=r['lp'].softmax(-1)*(r['lq']-r['lp'])
        m,h,_=components(r['lp'],r['a'])
        r['f']=(m+h).float()


def run(stage):
    torch.set_float32_matmul_precision('highest')
    old=torch.load(CACHE/(stage+'.pt'));new=torch.load(FRESH/(stage+'.pt'))
    assert len(new)==64 and len({r['sha'] for r in old+new})==112
    metrics(old[:24]+new)
    train1,train2=old[:8],old[8:16]
    model=load_model(stage);params=list(model.parameters())
    anchor=[p.detach().clone() for p in params]
    geom={}
    def grad(kind,rows):
        model.zero_grad(set_to_none=True)
        for r in rows:
            lp,d=point(model,r)
            if kind in ('A','fresh'):
                adv=r['a'] if kind=='A' else lp.detach().softmax(-1)*(r['lq']-lp.detach())
                obj=(adv*lp).sum(-1).mean()
            else:
                error=r['e'] if kind=='original' else r['e']-d.detach()
                obj=(d*error).mean()
            (obj/len(rows)).backward()
        assert all(p.grad is not None for p in params)
        v=[p.grad.detach() for p in params]
        model.zero_grad(set_to_none=True)
        n=norm(v)
        assert n>0 and math.isfinite(n)
        for x in v:
            x.div_(n)
        return v
    @torch.no_grad()
    def move(vec,scale):
        ss=0.
        for p,x in zip(params,vec):
            before=p.clone()
            p.add_(x,alpha=S0*scale)
            ss+=float(torch.linalg.vector_norm(p-before))**2
        length=math.sqrt(ss)
        assert abs(length-S0*scale)<1e-5
        return length
    @torch.no_grad()
    def score(rows):
        out=[]
        for r in rows:
            lp,d=point(model,r)
            out.append([float(((2*r['e']-d)*d).mean())]+[
                float((clipped(lp.double()-r['lp'],r[k])-r[k]).sum(-1).mean()) for k in ('a','f')])
        return out
    def evaluate(name,rows,phase):
        with torch.no_grad():
            for p,b in zip(params,anchor):
                p.copy_(b)
        path=0.
        if name.startswith('pooled/'):
            path=move(grad('A',train1+train2),float(name.split('/')[1]))
        elif name!='zero':
            path=move(grad('A',train1),.5)
            if name=='workA':
                for _ in range(2):
                    path+=move(grad('fresh',train2),.25)
            elif name=='AA':
                path+=move(grad('fresh',train2),.5)
            else:
                kind,w=name.split('/');w=float(w)
                if w==1:
                    direction=grad(kind,train2)
                else:
                    a=grad('fresh',train2)
                    c=grad(kind,train2)
                    cosine=sum(float(torch.dot(x.flatten(),y.flatten())) for x,y in zip(a,c))
                    geom[name]=cosine
                    for x,y in zip(a,c):
                        x.mul_(1-w).add_(y,alpha=w)
                    del c
                    length=norm(a)
                    assert length>0 and abs(length-math.sqrt((1-w)**2+w*w+2*w*(1-w)*cosine))<.001
                    for x in a:
                        x.div_(length)
                    direction=a
                path+=move(direction,.5)
                del direction
        with torch.no_grad():
            net=math.sqrt(sum(float(torch.linalg.vector_norm(p-b))**2 for p,b in zip(params,anchor)))
        vals=score(rows)
        assert np.isfinite(vals).all() and net<=path+1e-6
        print(stage,phase,name,flush=True)
        return dict(values=vals,path=path,net=net)
    hist=json.loads((PREVIOUS/(stage+'_calibration.json')).read_text())['cal']
    replay={}
    for name,archived in [('AA','AA'),('residual/1','AC')]:
        a=evaluate(name,old[16:24],'replay')
        drift=np.max(np.abs(np.asarray(a['values'])-hist[archived]['values']),axis=0)
        assert max(drift)<.0005,drift
        replay[name]=drift.tolist()
    grid=['zero']+[f'pooled/{s:g}' for s in GRID if s>0]
    names=grid+['AA']+[key(k,w) for k in ('original','residual') for w in WEIGHTS[1:]]
    cal={k:evaluate(k,new[:16],'cal') for k in names}
    ref=max(grid,key=lambda k:np.mean(cal[k]['values'],axis=0)[1])
    choices={r:select(cal,k) for r,k in [('primary',ref),('AA','AA'),('free',None)]}
    lock=dict(cal=cal,reference=ref,choices=choices,replay=replay)
    (HERE/(stage+'_cal.json')).write_text(json.dumps(lock,allow_nan=False))
    test_keys=['zero','AA','workA',ref,'original/1','residual/1']
    for choice in choices.values():
        for name in choice.values():
            if name and '/' in name:
                weight=float(name.split('/')[1])
                test_keys.extend(key(k,weight) for k in ('original','residual'))
    result={k:evaluate(k,new[16:],'test') for k in dict.fromkeys(test_keys)}
    (HERE/(stage+'_test.json')).write_text(json.dumps(dict(test=result,cosines=geom,
        params=sum(p.numel() for p in params),pairs=[len(r['pairs']) for r in new],
        work_tokens=[sum(len(r['prompt'])+23 for r in b) for b in (train1,train2)]),allow_nan=False))


if __name__=='__main__':
    run(sys.argv[1])
