import gzip
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

D=Path(__file__).resolve().parent
PREV=D.parent/'mechanism_audit'
sys.path.insert(0,str(PREV))
from audit import cache, fetch_states, components, solver
KS=(4,8,16,64)
METHODS=('P1','P2','P3','P4','donor','uniform')
SEEDS=(11,22,33)
def matching(g):
    rows=sum([json.loads((PREV/f'states_{g}_{f}.json').read_text()) for f in (0,1)],[])
    output=[]
    for r in rows:
        cand=sorted((v for v in rows if v['index']==r['index'] and v['prompt']!=r['prompt']),
                    key=lambda v:(abs(v['position']-r['position']),v['i']))[:8]
        v=min(cand,key=lambda v:(abs(v['Hp']-r['Hp']),abs(v['position']-r['position']),v['i']))
        output.append({**{k:r[k] for k in ['i','index','position','prompt','Hp']},
                       **{'donor_'+k:v[k] for k in ['i','index','position','prompt','Hp']}})
    (D/f'donors_{g}.json').write_text(json.dumps(output))
@torch.inference_mode()
def run(g,f):
    start=time.monotonic()
    s,t,meta=fetch_states(g,f)
    keep=[i for i,r in enumerate(meta) if r['index'] in (0,8,16,24,31)]
    s,t=s[keep].double(),t[keep].double()
    meta=[meta[i] for i in keep]
    matches={(r['i'],r['index']):r for r in json.loads((D/f'donors_{g}.json').read_text())}
    selected=[matches[r['i'],r['index']] for r in meta]
    donor_cache={i:torch.load(cache/f'{g}_{i}.pt')[0] for i in {r['donor_i'] for r in selected}}
    donor=torch.stack([donor_cache[r['donor_i']][r['index']] for r in selected]).cuda().double()
    ls=s.log_softmax(1); lq=t.log_softmax(1); q=lq.exp()
    order=t.argsort(dim=1,descending=True,stable=True)
    head=torch.zeros_like(s,dtype=torch.bool).scatter_(1,order[:,:16],True)
    hm=ls.masked_fill(~head,-torch.inf).logsumexp(1,keepdim=True)
    tm=ls.masked_fill(head,-torch.inf).logsumexp(1,keepdim=True)
    flat_h=hm-math.log(16); flat_t=tm-math.log(s.shape[1]-16)
    priors=[ls,torch.where(head,flat_h,ls),torch.where(head,ls,flat_t),
            torch.where(head,flat_h,flat_t),donor.log_softmax(1),torch.full_like(ls,-math.log(s.shape[1]))]
    for prior in priors[:4]:
        assert prior.logsumexp(1).abs().max()<1e-12
        assert (prior.masked_fill(~head,-torch.inf).logsumexp(1,keepdim=True)-hm).abs().max()<1e-12
        assert (prior.masked_fill(head,-torch.inf).logsumexp(1,keepdim=True)-tm).abs().max()<1e-12
    base=(q*(lq-ls)).sum(1)
    # Reproduction check for overlapping previous Gaussian fits.
    old={}
    with gzip.open(PREV/f'fits_{g}_{f}.jsonl.gz','rt') as stream:
        for line in stream:
            v=json.loads(line)
            if v['method']=='Gaussian':
                old[v['i'],v['index'],v['seed'],v['k'],v['prior']]=v['final']
    err=0
    data=[]
    for seed in SEEDS:
        basis=torch.load(cache/f'audit_Gaussian_{seed}.pt',map_location='cuda').double()
        for m,prior in zip(METHODS,priors):
            initial=(q*(lq-prior)).sum(1)
            for k in KS:
                b=basis[:k]
                for off in range(0,len(s),8):
                    ix=slice(off,off+8)
                    c,it,ok,grad,dec=solver(prior[ix],t[ix],b)
                    lp=(prior[ix]+c@b).log_softmax(1)
                    final=(q[ix]*(lq[ix]-lp)).sum(1)
                    parts=components(lq[ix],lp,order[ix],16)
                    assert final.isfinite().all() and (final<=initial[ix]+1e-9).all()
                    assert (parts.sum(1)-final).abs().max()<1e-10
                    for j,r in enumerate(meta[ix]):
                        cost=float(final[j])
                        if k in (16,64) and m in ('P1','uniform'):
                            err=max(err,abs(cost-old[r['i'],r['index'],seed,k,m=='P1']))
                        data.append([r['i'],r['index'],seed,METHODS.index(m),k,float(base[off+j]),float(initial[off+j]),cost,
                                     *parts[j].tolist(),int(it[j]),int(ok[j]),float(grad[j]),float(dec[j])])
    assert err<1e-7
    np.savez_compressed(D/f'fits_{g}_{f}.npz',rows=np.array(data),columns=np.array(
        'trajectory progress_index seed method k baseline initial final group_mass head tail iterations converged grad_inf decrement'.split()),methods=np.array(METHODS))
    (D/f'checks_{g}_{f}.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,previous_fit_max_error=err,rows=len(data),peak_bytes=torch.cuda.max_memory_allocated())))
if __name__=='__main__':
    if sys.argv[1]=='match':
        for g in ('Math','WildChat'):matching(g)
    else:run(sys.argv[1],int(sys.argv[2]))
