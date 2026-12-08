"""Held-out gradients, projected through the fit-fold adjoint identity."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.func import functional_call
from transformers import AutoModelForCausalLM

HERE=Path(__file__).resolve().parent
SPEC=HERE.parent
sys.path.insert(0,str(SPEC))
from spectrum import BASE, CACHE, Operator, norm2, save_json
sys.path.insert(0,str(SPEC.parents[1]/"residual_recovery/c_training_sources"))
from engine import first_step
from objectives import signal

def rank_sum(value):
    dist.all_reduce(value)
    return value

def eigensystem(cols):
    n=len(cols)
    h=np.zeros((n,n))
    for j,col in enumerate(cols):
        for i,x in enumerate(col[:n]):
            h[i,j]=h[j,i]=x
    lam,v=np.linalg.eigh(h)
    return lam[::-1].copy(),v[:,::-1].copy()

def basis(op,fold,report):
    path=CACHE/f"ca_fold{fold}.pt"
    state=torch.load(path,map_location="cuda")
    qrows=list(state["qs"].unbind(0))
    cols=state["cols"]
    z=state["next"]
    # Upstream only persisted every fourth step. Replay exactly its final steps.
    count=report["ritz_history"][-1]["n"]
    while len(cols)<count:
        qrows.append(z)
        g=op.vjp(fold,z)
        y=op.jvp(fold,g).double()
        del g
        Q=torch.stack(qrows)
        co=torch.zeros(len(qrows),dtype=torch.double,device="cuda")
        for _ in range(2):
            for j in range(0,len(qrows),8):
                block=Q[j:j+8].double()
                val=block@y
                y-=val@block
                co[j:j+8]+=val
        beta=y.norm().item()
        z=(y/beta).float()
        cols.append(co.tolist()+[beta])
    lam,v=eigensystem(cols)
    np.testing.assert_allclose(lam[:8],report["ritz_history"][-1]["values"][:8],rtol=1e-4)
    Q=torch.stack(qrows)
    Y=torch.stack([torch.as_tensor(v[:,j],device="cuda",dtype=torch.float32)@Q for j in range(8)])
    norms=[math.sqrt(norm2(op.vjp(fold,y))) for y in Y]
    return Y,torch.tensor(norms,device="cuda",dtype=torch.double)

@torch.no_grad()
def prepare(op):
    teacher=AutoModelForCausalLM.from_pretrained(str(Path(BASE).parent/"teacher"),dtype=torch.float32,
              attn_implementation="eager").cuda().eval()
    coeff=torch.load(op.root/"coeff.pt")
    cache={}
    for fold in (0,1):
        local=op.indices[fold][op.rank::dist.get_world_size()]
        for q,(tok,rows,_,sl) in zip(local,op.trajs[fold],strict=True):
            inp=op.inputs(tok)
            hq=teacher.model(**inp)[0][0,rows]
            hs=op.model.model(**inp)[0][0,rows]
            seeds=[torch.Generator(device="cuda").manual_seed(s+q*1000) for s in range(84200,84208)]
            all_ids=[];all_samples=[];masses=[]
            for j in range(0,len(rows),48):
                ix=slice(j,j+48)
                lq=(hq[ix]@teacher.lm_head.weight.T).log_softmax(1)
                p=(hs[ix]@op.model.lm_head.weight.T).softmax(1)
                ids=lq.topk(4,1).indices
                samples=torch.cat([torch.multinomial(p,1,generator=rng) for rng in seeds],1)
                all_ids.append(ids); all_samples.append(samples)
                masses.append(torch.stack([p.gather(1,ids).double().sum(1),lq.gather(1,ids).double().exp().sum(1)],1))
            cache[fold,sl.start]=dict(hq=hq,ids=torch.cat(all_ids),samples=torch.cat(all_samples),
                  masses=torch.cat(masses),coeff=float(coeff[op.hashes[q]]))
    return cache,teacher.lm_head.weight.detach()

def gradient(op,cache,wq,fold,method):
    op.model.zero_grad(set_to_none=True)
    op.model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    op.model.model.train()
    W=op.model.lm_head.weight
    W.grad=torch.zeros_like(W)
    for tok,rows,_,sl in op.trajs[fold]:
        x=cache[fold,sl.start]
        h=op.model.model(**op.inputs(tok))[0][0,rows]
        dh=torch.empty_like(h)
        with torch.no_grad():
            for j in range(0,len(h),48):
                ix=slice(j,j+48)
                lp=(h[ix]@W.T).log_softmax(1)
                lq=(x["hq"][ix]@wq.T).log_softmax(1)
                sampled=None
                if method=="st_recorded":
                    sampled=tok[0,rows[ix]+1,None]
                elif method.startswith("st_"):
                    sampled=x["samples"][ix,int(method[3:]):int(method[3:])+1]
                dl=signal(method,lp,lq,x["ids"][ix],sampled)*x["coeff"]
                dh[ix]=dl@W
                W.grad.addmm_(dl.T,h[ix])
        h.backward(dh)
    op.model.model.eval()
    op.model.model.gradient_checkpointing_disable()
    g={}
    for name,p in op.p.items():
        g[name]=rank_sum(p.grad.detach())
        p.grad=None
    return g

@torch.no_grad()
def tail_check(op,cache,fold,g):
    updated=first_step(op.p,g)
    body={k[6:]:v for k,v in updated.items() if k.startswith("model.")}
    w=updated["lm_head.weight"]
    sums=torch.zeros(4,device="cuda",dtype=torch.double)
    for tok,rows,_,sl in op.trajs[fold]:
        x=cache[fold,sl.start]
        h=functional_call(op.model.model,body,(),op.inputs(tok))[0][0,rows]
        for j in range(0,len(h),48):
            ix=slice(j,j+48)
            mass=(h[ix]@w.T).softmax(1).gather(1,x["ids"][ix]).double().sum(1)
            base,teacher=x["masses"][ix].T
            sums+=torch.stack([(1-base).sum(),(1-teacher).sum(),(base-mass).sum(),torch.ones_like(base).sum()])
    base,teacher,change,n=rank_sum(sums).tolist()
    return dict(base_tail=base/n,teacher_tail=teacher/n,actual_adamw_tail_change=change/n,positions=int(n))

def shard(op,g):
    # Each rank owns a contiguous slice of every tensor for direct difference norms.
    rank=op.rank
    return {k:v.flatten()[v.numel()*rank//4:v.numel()*(rank+1)//4] for k,v in g.items()}

def error_energy(op,part,ref):
    acc=torch.zeros((),device="cuda",dtype=torch.double)
    for k,x in part.items():
        for a,b in zip(x.split(2**20),ref[k].split(2**20),strict=True):
            acc+=(a.double()-b.cuda().double()).square().sum()
    return rank_sum(acc).item()

def projection(op,fit,g,Y,yn,axis,axis_norm):
    j=op.jvp(fit,g).double()
    return np.array([((y.double()@j)/n).item() for y,n in zip(Y,yn)]),float((axis.double()@j).item()/axis_norm)

def energy(v,gram,k):
    a=np.linalg.solve(np.linalg.cholesky(gram[:k,:k]),v[:k])
    return float(a@a)

def run_fold(op,cache,wq,fit):
    test=1-fit
    path=HERE/f"fit{fit}.json"
    old=json.loads((SPEC/f"ca_fold{fit}.json").read_text())
    gram=np.asarray(old["gram"])
    gram=(gram+gram.T)/2
    Y,yn=basis(op,fit,old)
    axis=op.labels(fit)["A"]
    an=math.sqrt(norm2(op.vjp(fit,axis)))
    def project(g):
        return projection(op,fit,g,Y,yn,axis,an)
    labels=op.labels(test)
    for arm in ("A","CA"):
        g=op.vjp(test,labels[arm])
        v,c=project(g)
        n=norm2(g)
        coverage=energy(v,gram,8)/n
        assert abs(coverage-old["subspaces"]["8"]["energy_fraction"][arm])<.003,(arm,coverage)
        assert abs(c*c/n-old["baseline"]["energy_fraction"][arm])<.003
        if arm=="A":
            a_ref={k:w.cpu() for k,w in shard(op,g).items()}
            a_vec,a_ax,a_n=v,c,n
        del g
    progress=path.with_suffix(".progress.json")
    results=json.loads(progress.read_text()) if progress.exists() else {}
    for method in ("full","normalized","ta","st_recorded",*(f"st_{i}" for i in range(8))):
        if method!="full" and method in results:
            continue
        g=gradient(op,cache,wq,test,method)
        v,c=project(g)
        n=norm2(g)
        part=shard(op,g)
        if method=="full":
            full_ref={k:w.cpu() for k,w in part.items()}
            f_vec,f_ax,f_n=v,c,n
        entry=dict(norm2=n,signed_spectral=v.tolist(),signed_A_axis=c)
        for name,ref,v0,c0,n0 in (("full",full_ref,f_vec,f_ax,f_n),("historical_A",a_ref,a_vec,a_ax,a_n)):
            err=error_energy(op,part,ref)
            de=v-v0
            entry[name]=dict(error2=err,relative_norm=math.sqrt(err/n0),signed_A_axis_difference=c-c0,
                projected2={str(k):energy(de,gram,k) for k in (1,4,8)},A_axis2=(c-c0)**2)
        if method in ("full","normalized","ta"):
            entry["tail_probe"]=tail_check(op,cache,test,g)
        results[method]=entry
        del g,part
        if not op.rank:
            print("fit",fit,method,round(time.monotonic()-START,1),flush=True)
            save_json(path.with_suffix(".progress.json"),results)
    if not op.rank:
        save_json(path,dict(fit=fit,test=test,methods=results,ritz_norms=yn.tolist(),fit_A_norm=an,
                 peak_bytes=torch.cuda.max_memory_allocated(),elapsed=time.monotonic()-START,validation="A and C-A V8 and A-axis coverages within 0.3 pp"))
        path.with_suffix(".progress.json").unlink()
    dist.barrier()

if __name__=="__main__":
    START=time.monotonic()
    op=Operator(ca=True)
    cache,wq=prepare(op)
    for fold in (0,1):
        if not (HERE/f"fit{fold}.json").exists():
            run_fold(op,cache,wq,fold)
    dist.destroy_process_group()
