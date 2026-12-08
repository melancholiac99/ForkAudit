"""Numerical checks on the complete parameter direction and admission signs."""
import json
import sys

import numpy as np
import torch
from data import CACHE, HERE, load, save
from engine import kw,setup


def native(g):
    sys.path.insert(0,str(HERE.parent/'shared_direction'))
    from packets import shards
    parts=[shards(x) for x in ['C0','C1']]
    assert all(set(p)==set(g) for p in parts)
    total=np.zeros(3); halfnorm=np.zeros(2)
    for k,w in g.items():
        a,b=[sorted(p[k],key=lambda x:x[1]) for p in parts]
        start=0
        for (s,o,u),(s2,o2,v) in zip(a,b,strict=True):
            assert s==s2==tuple(w.shape) and o==o2==start and u.numel()==v.numel()
            for i in range(0,u.numel(),131072):
                uc=u[i:i+131072].double();vc=v[i:i+131072].double()
                x=w.flatten()[o+i:o+i+len(uc)].double();y=uc+vc
                total+=[x@x,y@y,x@y]
                halfnorm += [uc@uc,vc@vc]
            start+=u.numel()
        assert start==w.numel()
    n,m,d=total
    return dict(norm=n**.5,native_recombined_norm=m**.5,cosine=d/(n*m)**.5,
                relative_error=(max(n+m-2*d,0)/m)**.5,half_norms=np.sqrt(halfnorm).tolist())


@torch.no_grad()
def score():
    model=setup()
    targets=np.load(HERE/'targets.npz')['targets']
    agreement=np.zeros(len(targets),bool)
    diffs=[]
    for row in load():
        q=row['q']; rows=row['pred'].cuda()
        h=model.model(**kw(row,int(rows[-1])+1))[0][0,rows];lp=[]
        for s in range(0,len(h),64):
            ids=row['ids'][s:s+64].cuda()
            lp.append(model.lm_head(h[s:s+64]).log_softmax(-1).gather(1,ids).cpu())
        lp=torch.cat(lp)
        diffs.append((lp-row['lp']).abs().flatten().numpy())
        keep=np.where(targets[:,0]==q)[0];pairs=targets[keep];t=pairs[:,1].astype(int)
        ids=row['ids'][t].numpy()
        u=(ids==pairs[:,2,None]);v=(ids==pairs[:,3,None])
        assert (u.sum(1)==1).all() and (v.sum(1)==1).all()
        def direct(arm):
            g=row[arm]-lp.double().exp()*row[arm].double().sum(1,keepdim=True)
            return g[t,u.argmax(1)]-g[t,v.argmax(1)]
        agreement[keep]=((direct('a')>0)&(direct('c')<0)).numpy()
    np.savez_compressed(HERE/'score_check.npz',same_signs=agreement)
    all_d=np.concatenate(diffs)
    return dict(abs_lp_error_quantiles=np.quantile(all_d,[.5,.95,.99,1]).tolist(),
                census_both_signs=int(agreement.sum()),grid_both_signs=int(agreement[targets[:,4]>0].sum()))


if __name__=='__main__':
    torch.set_num_threads(2)
    n=native(torch.load(CACHE/'full.pt',mmap=True,weights_only=True))
    assert n['cosine']>.99
    save(HERE/'numerics.json',dict(native=n,scores=score()))
