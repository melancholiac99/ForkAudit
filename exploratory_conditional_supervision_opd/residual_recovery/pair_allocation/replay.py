"""Frozen AdamW counterfactuals; public selector inputs have no exact pair labels."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.func import functional_call

from design import ARMS,features,gaps,grid_and_pool,panel,repair,split

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"c_training_sources"
sys.path.insert(0,str(SOURCE))
from data import load,save
from engine import accumulate,collect,first_step,getgrad,kw,setup

STORE=Path(os.environ.get("PAIR_ALLOCATION_SCRATCH","/dev/shm/opd-pair-allocation-v1"))
STORE.mkdir(exist_ok=True)

def store(path,**arrays):
    tmp=path.with_suffix(".partial.npz")
    np.savez_compressed(tmp,**arrays)
    tmp.replace(path)

@torch.no_grad()
def score(model,params,x,grid):
    rows=x["pred"][grid].cuda()
    body={k[6:]:v for k,v in params.items() if k.startswith("model.")}
    h=functional_call(model.model,body,(),kw(x,int(rows.max())+1))[0][0,rows]
    ids=x["ids"][grid].cuda()
    return (params["lm_head.weight"][ids]*h[:,None,:]).sum(-1).cpu().double().numpy()

def repair_gradient(model,x,grid,keys,indices):
    k,i,j=keys[indices].T
    ts=grid[k]
    assert len(set(ts))==len(ts)
    # Only two teacher values enter an exact repair; all remaining supervision is C.
    lp=x["lp"].double().numpy(); c=x["c"].double().numpy(); lq=x["lq"].double().numpy()
    a=torch.zeros(len(ts),16,dtype=torch.float32)
    for n,(t,u,v) in enumerate(zip(ts,i,j)):
        d=repair(lp,c,lq,t,u,v)
        a[n,u]=d
        a[n,v]=-d
    assert torch.all(a.sum(1).abs()<1e-7)
    sub=dict(x,pred=x["pred"][ts],ids=x["ids"][ts],lp=x["lp"][ts],c=a)
    return getgrad(model,sub)

def apply(model,x,grid,keys,chosen,bg):
    g=repair_gradient(model,x,grid,keys,chosen)
    for k in g:
        g[k].add_(bg[k])
    return score(model,first_step(dict(model.named_parameters()),g),x,grid)

def run(stage,rank):
    start=time.monotonic()
    model=setup()
    data=load()
    donor,folds=split(data)
    target=sorted(folds[0]+folds[1])[rank::4]
    for q in donor:
        accumulate(model,data[q])
    gd=collect(model)
    if stage=="single":
        updated=first_step(dict(model.named_parameters()),gd)
        for q in target:
            x=data[q]
            lp=x["lp"].double().numpy()
            grid,decision,keys=grid_and_pool(lp,q)
            base=score(model,dict(model.named_parameters()),x,grid)
            donor_z=score(model,updated,x,grid)
            public=features(lp[grid],x["c"][grid].double().numpy(),base,donor_z,keys)
            assert np.isfinite(public).all()
            store(STORE/f"public{q}.npz",keys=keys,decision=decision,grid=grid,
                  features=public,base=base,donor=donor_z)
        del updated
    cpu={k:v.cpu() for k,v in gd.items()}
    del gd
    if stage=="joint":
        choices=json.loads((HERE/"locked_choices.json").read_text())
        assert choices["donors"]==donor and choices["folds"]==folds
    for q in target:
        path=STORE/f"{stage}{q}.npz"
        if path.exists():
            continue
        x=data[q]
        with np.load(STORE/f"public{q}.npz") as f:
            grid,keys,decision=(f[k] for k in ("grid","keys","decision"))
        bg=getgrad(model,x)
        for k in bg:
            bg[k].add_(cpu[k].cuda())
        baseline=score(model,first_step(dict(model.named_parameters()),bg),x,grid)
        if stage=="single":
            eligible=np.flatnonzero(np.isin(keys[:,0],decision))
            z=[]; y=[]
            teacher=x["lq"][grid].double().numpy()
            initial=gaps(baseline,teacher,keys)
            for idx in eligible:
                result=apply(model,x,grid,keys,[idx],bg)
                y.append(panel(initial-gaps(result,teacher,keys),keys,decision))
                z.append(result)
            store(path,idx=eligible,y=np.asarray(y),post=np.stack(z),
                  bg=baseline,teacher=teacher)
        else:
            with np.load(STORE/f"single{q}.npz") as f:
                assert abs(baseline-f["bg"]).max()<.0001
            cache={}
            all_z=[]
            for arm in ARMS:
                selected=choices["choices"][str(q)][arm]
                assert np.array_equal(keys[selected,0],decision)
                group=tuple(selected)
                if group not in cache:
                    cache[group]=apply(model,x,grid,keys,selected,bg)
                all_z.append(cache[group])
            if q in (folds[0][0],folds[1][0]):
                # Independently edit the dense trajectory, then take a new backward.
                direct=[]
                for arm in ARMS:
                    edited=x["c"].clone()
                    for idx in choices["choices"][str(q)][arm]:
                        k,i,j=keys[idx]
                        t=grid[k]
                        d=repair(x["lp"].double().numpy(),x["c"].double().numpy(),x["lq"].double().numpy(),t,i,j)
                        edited[t,i]+=d
                        edited[t,j]-=d
                    exact=getgrad(model,dict(x,c=edited))
                    for name in exact:
                        exact[name].add_(cpu[name].cuda())
                    direct.append(score(model,first_step(dict(model.named_parameters()),exact),x,grid))
                    del exact
                store(STORE/f"direct{q}.npz",z=np.stack(direct))
            store(path,z=np.stack(all_z),arms=np.array(ARMS),bg=baseline)
        del bg
        print(stage,q,round(time.monotonic()-start,1),flush=True)
    save(STORE/f"{stage}-worker{rank}.json",dict(seconds=time.monotonic()-start,
           peak_bytes=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name()))

if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]))
