"""Evaluate fixed, cross-question, identical-token-pair reversals."""
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from match import ARMS,HERE,CALIPER,CLOSE,load_scores,pair_rows,match


def shifts(data, rows, tag):
    z = data['Base'][tag].reshape(-1,16).astype(float)
    w = np.exp(z-z.max(1,keepdims=True))
    w /= w.sum(1,keepdims=True)
    centered = z-(w*z).sum(1,keepdims=True)
    var=(w*centered**2).sum(1,keepdims=True)
    s,i,j = [rows[k] for k in ('s','i','j')]
    def gap(x):
        return x[s,i]-x[s,j]
    out={}
    for arm in data:
        x = data[arm][tag].reshape(-1,16).astype(float)
        d=x-z
        dc=d-(w*d).sum(1,keepdims=True)
        beta=(w*dc*centered).sum(1,keepdims=True)/np.where(var>0,var,1)
        out[arm]=(gap(x),gap(d),gap(dc-beta*centered))
    return out


def summands(scores,p,n):
    out={}
    for arm,(x,d,v) in scores.items():
        right=(d[p]>0)&(d[n]<0)
        wrong=(d[p]<0)&(d[n]>0)
        entry=dict(strict=right,opposite=wrong,net=right.astype(float)-wrong,
                   final=(x[p]>0)&(x[n]<0),
                   ordered=(1+np.sign(d[p]-d[n]))/2,
                   signed_contrast=d[p]-d[n],adjusted_strict=(v[p]>0)&(v[n]<0))
        for label,vec,teacher in [('raw',d,scores['Teacher'][1]),('adjusted',v,scores['Teacher'][2])]:
            target=teacher[p]-teacher[n]
            diff=vec[p]-vec[n]
            entry[label+'_energy']=target**2
            entry[label+'_saved']=target**2-(diff-target)**2
        out[arm]=entry
    return out


def estimates(entries,weights):
    den=weights@entries['count']
    def divide(a,b):
        return np.divide(a,b,out=np.full(np.shape(a),np.nan),where=b!=0)
    metrics={k:divide(weights@v,den) for k,v in entries.items() if k not in (
        'count','raw_energy','raw_saved','adjusted_energy','adjusted_saved')}
    for key in ('raw','adjusted'):
        metrics[key+'_recovery']=divide(weights@entries[key+'_saved'],weights@entries[key+'_energy'])
    return metrics


def packed(x):
    return dict(value=float(x[0]), ci95=np.nanquantile(x[1:],[.025,.975]).tolist(),
                valid_draws=int(np.isfinite(x[1:]).sum()))


def analyze(data,rows,p,n,tag,counts):
    values=summands(shifts(data,rows,tag),p,n)
    a,b=rows['q'][p],rows['q'][n]
    dyads=np.stack([np.minimum(a,b),np.maximum(a,b)],1)
    distinct,di=np.unique(dyads,axis=0,return_inverse=True)
    bootstrap=np.vstack([np.ones(len(distinct)),counts[:,distinct[:,0]]*counts[:,distinct[:,1]]])
    keys=np.stack([rows['lo'][p],rows['hi'][p]],1)
    _,ident,frequency=np.unique(keys,axis=0,return_inverse=True,return_counts=True)
    results={}
    draws={}
    for arm,entry in values.items():
        entries={**entry,'count':np.ones(len(p))}
        sums={k:np.bincount(di,weights=v,minlength=len(distinct)) for k,v in entries.items()}
        samples=estimates(sums,bootstrap)
        draws[arm]=samples
        unit={k:np.bincount(ident,weights=v,minlength=len(frequency)) for k,v in entries.items()}
        balanced=estimates(unit,1./frequency)
        # Explicitly leave out one token-pair identity at a time.
        loo={k:v.sum()-v for k,v in unit.items()}
        without=loo['strict']/np.maximum(loo['count'],1)
        later=(rows['s'][p]%64!=0)&(rows['s'][n]%64!=0)
        after=estimates(entries,later.astype(float)) if later.any() else {}
        results[arm]=dict(metrics={k:packed(x) for k,x in samples.items()},
                          identity_balanced={k:float(x) for k,x in balanced.items()},
                          later_only={k:float(x) for k,x in after.items()},
                          leave_one_identity_out_strict_range=[float(without.min()),float(without.max())] if len(frequency)>1 else None)
    comparisons={f'F-{y}':{k:packed(draws['F'][k]-draws[y][k]) for k in
                            ('strict','opposite','net','final','ordered','raw_recovery','adjusted_recovery')}
                 for y in ('A','M')}
    return dict(arms=results,comparisons=comparisons),values


def save_matches(name, rows, p, n, values, data):
    with (HERE/f'{name}_matches.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['lo','hi','plus_qid','plus_depth','plus_base_gap','plus_teacher_gap',
                         'minus_qid','minus_depth','minus_base_gap','minus_teacher_gap',
                         *[f'{arm}_{key}' for arm in ARMS for key in ('plus_shift','minus_shift','strict','final')]])
        scores=shifts(data,rows,'fp32')
        for k,(u,v) in enumerate(zip(p,n)):
            parts=[int(rows[key][u]) for key in ('lo','hi')]
            for m in (u,v):
                parts.extend([data['Base']['qid'][rows['q'][m]],rows['s'][m]%64,rows['b'][m],rows['t'][m]])
            for arm in ARMS:
                parts.extend([scores[arm][1][u],scores[arm][1][v],int(values[arm]['strict'][k]),int(values[arm]['final'][k])])
            writer.writerow(parts)


def run():
    data=load_scores()
    rows=pair_rows(data)
    rng=np.random.default_rng(20261124)
    indices=rng.integers(0,32,(10000,32))
    counts=np.stack([(indices==i).sum(1) for i in range(32)],axis=1)
    results={}
    for name in ('strong','weak'):
        p,n,coverage=match(rows,name=='strong')
        result=results[name]=dict(coverage=coverage)
        if len(p)==0: continue
        assert np.all(rows['q'][p]!=rows['q'][n])
        states=rows['s'][np.r_[p,n]]
        pairs=Counter(zip(rows['lo'][p].tolist(),rows['hi'][p].tolist()))
        qs=Counter((states//64).tolist())
        coverage.update(questions=len(qs),distinct_states=len(set(states.tolist())),identities=len(pairs),
                        dyads=len(set(tuple(sorted((rows['q'][i],rows['q'][j]))) for i,j in zip(p,n))),
                        later_matches=int(((rows['s'][p]%64!=0)&(rows['s'][n]%64!=0)).sum()),
                        median_base_mismatch=float(np.median(abs(rows['b'][p]-rows['b'][n]))),
                        quartiles_top16_higher_rank=np.quantile(np.maximum(rows['i'][np.r_[p,n]],rows['j'][np.r_[p,n]])+1,[.25,.5,.75]).tolist(),
                        quartiles_depth=np.quantile(states%64,[.25,.5,.75]).tolist(),
                        top_identities=[dict(lo=i,hi=j,n=c) for (i,j),c in pairs.most_common(10)],
                        max_question_endpoint_share=max(qs.values())/(2*len(p)))
        for tag in ('fp32','bf16'):
            result[tag], values=analyze(data,rows,p,n,tag,counts)
            if tag=='fp32': save_matches(name,rows,p,n,values,data)
        bf=shifts(data,rows,'bf16')
        result['bf16_selection_stability']=dict(
            teacher_still_reverses=int(((bf['Teacher'][0][p]>0)&(bf['Teacher'][0][n]<0)).sum()),
            base_same_nonzero_sign=int(((bf['Base'][0][p]*bf['Base'][0][n])>0).sum()),
            teacher_tied_either=int(((bf['Teacher'][0][p]==0)|(bf['Teacher'][0][n]==0)).sum()),
            teacher_wrong_orientation_either=int(((bf['Teacher'][0][p]<0)|(bf['Teacher'][0][n]>0)).sum()),
            base_tied_either=int(((bf['Base'][0][p]==0)|(bf['Base'][0][n]==0)).sum()))
    (HERE/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run()
