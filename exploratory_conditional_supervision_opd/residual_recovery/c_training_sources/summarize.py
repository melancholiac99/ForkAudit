import csv
import json
from collections import Counter

import numpy as np

from data import CACHE,HERE,save


def bootstrap(q,value):
    rng=np.random.default_rng(20261208)
    sums=np.bincount(q,weights=value,minlength=64)
    n=np.bincount(q,minlength=64)
    draws=rng.integers(0,64,(10000,64))
    den=n[draws].sum(1)
    vals=sums[draws].sum(1)[den>0]/den[den>0]
    return dict(mean=float(np.mean(value)),ci95=np.quantile(vals,[.025,.975]).tolist())


def detail(target,own,trajectory,full):
    q=target[:,0].astype(int)
    out=dict(pairs=len(q),questions=len(np.unique(q)),positions=len(np.unique(target[:,:2],axis=0)))
    for name,v in [('self',own),('trajectory',trajectory),('full',full),('within_increment',trajectory-own),
                   ('other_increment',full-trajectory)]:
        out[name]=dict(signed=bootstrap(q,v),positive=bootstrap(q,v>0),median=float(np.median(v)))
    event=(own<0)&(trajectory<0)&(full>0)
    opposite=(own>0)&(trajectory>0)&(full<0)
    out.update(primary=bootstrap(q,event),primary_n=int(event.sum()),primary_questions=len(np.unique(q[event])),
            primary_positions=len(np.unique(target[event,:2],axis=0)),
            n_negative_before_other=int(((own<0)&(trajectory<0)).sum()),
            opposite_n=int(opposite.sum()), patterns=dict(Counter(''.join('+' if v>0 else '-' if v<0 else '0' for v in row)
                  for row in np.stack([own,trajectory,full],axis=1))))
    uq,ix,counts=np.unique(target[:,:2],axis=0,return_inverse=True,return_counts=True)
    out['state_balanced_primary']=float(np.mean(np.bincount(ix,weights=event)/counts))
    # Fixed sensitivity in the original units of the moved log odds.
    for eps in (1.e-6,1.e-5):
        out[f'primary_all_clear_{eps}']=int(((own < -eps)&(trajectory < -eps)&(full > eps)).sum())
    return out


def main():
    targets=np.load(HERE/'targets.npz')['targets']
    n=len(targets)
    grid=targets[:,4].astype(bool)
    own,trajectory,full=(np.full((n,2),np.nan) for _ in range(3))
    for q in np.unique(targets[:,0]).astype(int):
        x=np.load(CACHE/f'fullq{q}.npz');y=np.load(CACHE/f'question{q}.npz')
        np.testing.assert_array_equal(x['idx'],y['idx'])
        assert (targets[x['idx'],0]==q).all()
        full[x['idx']]=x['out'];trajectory[y['idx']]=y['trajectory'];own[y['self_idx']]=y['own']
    assert np.isfinite(full).all() and np.isfinite(trajectory).all()
    assert np.isfinite(own[grid]).all() and np.isnan(own[~grid]).all()
    held=np.concatenate([np.load(CACHE/f'held_{r}.npz')['records'] for r in range(4)])
    held=held[np.argsort(held[:,0])]
    assert len(held)==216 and len(np.unique(held[:,0]))==216 and np.array_equal(held[::2,0]+1,held[1::2,0])
    hdir=HERE.parent/'high_probability_reversals'
    with (hdir/'matches_5pct.csv').open() as f: ev=list(csv.DictReader(f))
    qs=json.loads((hdir/'results.json').read_text())['questions']
    dyads=np.array([qs.index(ev[int(i)]['qid']) for i in held[:,0]]).reshape(-1,2)
    rng=np.random.default_rng(20261208)
    draw=rng.integers(0,32,(10000,32));ct=np.stack([(draw==i).sum(1) for i in range(32)],axis=1)
    mult=ct[:,dyads[:,0]]*ct[:,dyads[:,1]]
    out={}
    for k,mode in enumerate(('first_order','adamw')):
        s,t,f=own[:,k],trajectory[:,k],full[:,k]
        q=targets[:,0].astype(int)
        h=held[:,k+1].reshape(-1,2)
        both=(h>0).all(1); hm=h.mean(1)
        denom=mult.sum(1); valid=denom>0
        out[mode]=dict(grid=detail(targets[grid],s[grid],t[grid],f[grid]),census=dict(n=n,questions=len(np.unique(q)),
             trajectory_positive=bootstrap(q,t>0),full_positive=bootstrap(q,f>0),
             other_flip_to_positive=bootstrap(q,(t<0)&(f>0)),other_flip_to_negative=bootstrap(q,(t>0)&(f<0)),
             other_increment=bootstrap(q,f-t)),heldout=dict(pairs=len(h),both=int(both.sum()),
             opposite=int((h<0).all(1).sum()),mean=float(hm.mean()),
             ci95_mean=np.quantile((mult@hm)[valid]/denom[valid],[.025,.975]).tolist(),
             ci95_both=np.quantile((mult@both)[valid]/denom[valid],[.025,.975]).tolist()))
    np.savez_compressed(HERE/'responses.npz',self_grid=own[grid],trajectory=trajectory,full=full,held=held)
    save(HERE/'results.json',out)
    for mode in out:
        g=out[mode]['grid']
        print(mode,g['primary_n'],g['opposite_n'],g['patterns'],out[mode]['heldout'])

if __name__=='__main__':main()
