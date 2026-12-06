import json
from collections import Counter
import numpy as np
import torch
from run import D, DEPTHS, GROUPS, SEED, save
from score import CACHE, kl


def stats(values):
    if not values:
        return None
    a = np.array(values, dtype=float)
    return dict(n=len(a), mean=float(a.mean()), quantiles=np.quantile(a,[0,.1,.25,.5,.75,.9,1]).tolist())


def repeated(ids):
    grams = list(zip(*(ids[i:] for i in range(8))))
    counts = Counter(grams)
    cover = set()
    for i,g in enumerate(grams):
        if counts[g]>1:
            cover.update(range(i,i+8))
    return len(cover)/len(ids)


def recovery():
    targets = torch.load(CACHE/'targets.pt')
    banks = {g:torch.load(CACHE/(g+'.pt')) for g in ('Self','Empty-original','WildChat')}
    names = ['manual', *banks]
    donors = {g:torch.stack(list(v.values())).mean(0) for g,v in banks.items()}
    donors['manual'] = torch.load(CACHE/'manual.pt')
    records = []
    for i,(depths,z,t) in targets.items():
        others = [v for j,v in banks['Self'].items() if i!=j]
        donors['Self'] = torch.stack(others).mean(0)
        base = kl(t,z)
        assert kl(t,z.double()+(t-z).double()).abs().max()<1e-10
        for j,d in enumerate(depths):
            records.append(dict(i=i,depth=d,base=float(base[j]),
                **{g:kl(t[j],z[j].double()+donors[g]).item() for g in names}))
    save('transfers.json',records)
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0,32,(10000,32))
    out = {}
    for dep in [0,*DEPTHS]:
        summed = np.zeros((32,5))
        for r in records:
            if not dep or r['depth']==dep:
                summed[r['i']] += [r['base']]+[r[g] for g in names]
        s = summed.sum(0)
        bs = summed[indices].sum(1)
        bs = bs[bs[:,0]>0]
        est = 1-s[1:]/s[0]
        sims = 1-bs[:,1:]/bs[:,:1]
        out[dep] = {g:dict(E=est[j],ci=np.quantile(sims[:,j],[.025,.975]).tolist(),
            difference_vs_manual=est[j]-est[0],diff_ci=np.quantile(sims[:,j]-sims[:,0],[.025,.975]).tolist(),
            base=s[0],transfer=s[j+1]) for j,g in enumerate(names)}
    return out


def main():
    results = {}
    for g in GROUPS:
        data=json.loads((D/(g+'.json')).read_text())
        states=json.loads((D/('states_'+g+'.json')).read_text())
        assert len(data)==32 and len({r['i'] for r in data})==32
        assert all((r['finish']=='eos' and r['ids'][-1]==151643) or
                   (r['finish']=='length' and len(r['ids'])==2048 and 151643 not in r['ids']) for r in data)
        lens=[len(r['ids']) for r in data]
        s=dict(length=stats(lens),tokens=sum(lens),eos=sum(r['finish']=='eos' for r in data),
               repetition8_coverage=stats([repeated(r['ids']) for r in data]),depths={})
        for dep in DEPTHS:
            rows=[r for r in states if r['depth']==dep]
            s['depths'][dep]=dict(live=len(rows), **{key:stats([r[key] for r in rows if r[key] is not None])
                                    for key in ['fkl','rkl','sampled_lr','rerank']})
        results[g]=s
    save('results.json',dict(groups=results,transfer=recovery(),quantiles=[0,.1,.25,.5,.75,.9,1]))
if __name__=='__main__':
    main()
