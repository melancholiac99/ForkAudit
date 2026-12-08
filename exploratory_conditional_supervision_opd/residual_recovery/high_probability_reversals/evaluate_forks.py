"""Apply registered thresholds before matching. Archive matched endpoint scores."""
import csv
import hashlib
import json
import sys

import numpy as np
from forward import HERE, CACHE, FILES, trajectories

sys.path.insert(0,str(HERE.parent/'context_reversals'))
from match import CLOSE, CALIPER, match
from analyze import shifts, summands, estimates, packed


def eligible(ids, data, logz, meta):
    base = data['Base']['fp32'].astype(float)
    teacher = data['Teacher']['fp32'].astype(float)
    probs = np.exp(base-logz[:,None])
    pieces = []
    for a,b in zip(*np.triu_indices(16,1)):
        gap = base[:,a]-base[:,b]
        state = np.flatnonzero((probs[:,a]>=.01)&(probs[:,b]>=.01)&(abs(gap)<=CLOSE)&(gap!=0))
        first = ids[state,a]<ids[state,b]
        i,j = np.where(first,a,b),np.where(first,b,a)
        pieces.append(dict(s=state, q=meta[state,0], i=i, j=j, lo=ids[state,i],hi=ids[state,j],
              b=base[state,i]-base[state,j],t=teacher[state,i]-teacher[state,j],
              probmin=np.minimum(probs[state,i],probs[state,j]),mass=probs[state,i]+probs[state,j]))
    return {k:np.concatenate([v[k] for v in pieces]) for k in pieces[0]}


def analyze(tier,rows,p,n,coverage,data,meta,names,counts):
    endpoints=np.r_[p,n]
    states=rows['s'][endpoints]
    q1,q2=rows['q'][p],rows['q'][n]
    dyads,di=np.unique(np.sort(np.stack([q1,q2],axis=1),axis=1),axis=0,return_inverse=True)
    keys,ii,freq=np.unique(np.stack([rows['lo'][p],rows['hi'][p]],axis=1),axis=0,return_counts=True,return_inverse=True)
    hits=(meta[states,3]==rows['lo'][endpoints]) | (meta[states,3]==rows['hi'][endpoints])
    distinct=np.unique(endpoints)
    unique_hits=(meta[rows['s'][distinct],3]==rows['lo'][distinct])|(meta[rows['s'][distinct],3]==rows['hi'][distinct])
    coverage.update(prompts=len(set(meta[states,0])),identities=len(keys),dyads=len(dyads),states=len(set(states)),
        modal_identity_share=float(max(freq)/len(p)),sampled_in_pair=int(hits.sum()),endpoint_count=len(hits),
        unique_sampled_in_pair=int(unique_hits.sum()),unique_pair_endpoints=len(distinct),
        median_mass=float(np.median(rows['mass'][endpoints])),median_depth=float(np.median(meta[states,2])),
        primary_coverage_standard_met=bool(len(dyads)>=20 and len(keys)>=10 and len(set(meta[states,0]))>=12))
    assert (q1!=q2).all() and (rows['b'][p]*rows['b'][n]>0).all()
    assert np.max(np.abs(rows['b'][p]-rows['b'][n]))<=CALIPER
    assert np.min(rows['probmin'][endpoints])>=tier
    score=shifts(data,rows,'fp32')
    stat=summands(score,p,n)
    draws={}
    arms={}
    weights=np.vstack([np.ones(len(dyads)),counts[:,dyads[:,0]]*counts[:,dyads[:,1]]])
    for arm,vals in stat.items():
        entries=dict(**vals,count=np.ones(len(p)))
        grouped={k:np.bincount(di,weights=v,minlength=len(dyads)) for k,v in entries.items()}
        sampled=estimates(grouped,weights)
        draws[arm]=sampled
        arms[arm]=dict(metrics={key:packed(v) for key,v in sampled.items()},
            identity_balanced={k:float(v) for k,v in estimates(entries,1/freq[ii]).items()})
    contrasts={f'F-{other}':{k:packed(draws['F'][k]-draws[other][k]) for k in draws['F']} for other in ('M','A')}
    assert draws['Teacher']['strict'][0]==1 and draws['Teacher']['raw_recovery'][0]==1 and draws['Base']['strict'][0]==0
    with (HERE/f'matches_{round(tier*100)}pct.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['match','side','qid','archive','depth','lo','hi','base_gap','teacher_gap',
                    'pair_mass','min_prob','sampled_id',*[f'{a}_shift' for a in score]])
        for j,(u,v) in enumerate(zip(p,n)):
            for side,r in [('plus',u),('minus',v)]:
                state=rows['s'][r]
                q,src,depth,token=meta[state]
                w.writerow([j,side,names[q],src,depth,*[rows[k][r] for k in ('lo','hi','b','t','mass','probmin')],
                            token,*[x[1][r] for x in score.values()]])
    return dict(coverage=coverage,arms=arms,paired=contrasts),states


def main():
    archive=np.load(CACHE/'support.npz')
    ids,meta=archive['ids'],archive['meta']
    data={}
    for arm in ('Base','Teacher','A','F','M'):
        with np.load(CACHE/f'{arm}.npz') as f:
            data[arm]={'fp32':f['fp32']}
            if arm=='Base':
                logz=f['logZ'].astype(float)
        assert data[arm]['fp32'].shape==ids.shape
    assert (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
    allrows=eligible(ids,data,logz,meta)
    traj=trajectories()
    names=[x[0] for x in traj[:32]]
    counts=np.random.default_rng(20261124).integers(0,32,(10000,32))
    counts=np.stack([(counts==i).sum(1) for i in range(32)],axis=1)
    results=dict(questions=names,unique_states=len(ids),original_states=sum(len(x[4]) for x in traj),
                 sources={str(p.relative_to(HERE.parents[2])):hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES},
                 tiers={})
    for tier in (.05,.01,.10):
        rows={k:v[allrows['probmin']>=tier] for k,v in allrows.items()}
        p,n,cov=match(rows)
        if len(p):
            results['tiers'][str(tier)],_=analyze(tier,rows,p,n,cov,data,meta,names,counts)
        else:
            results['tiers'][str(tier)]={'coverage':cov}
    # Retain all states with any eligible Base pair so the published match can be reconstructed.
    states=np.unique(allrows['s'])
    np.savez_compressed(HERE/'candidate_scores.npz',state=states,ids=ids[states],meta=meta[states],
                        base_logZ=logz[states],**{a:d['fp32'][states] for a,d in data.items()})
    (HERE/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
