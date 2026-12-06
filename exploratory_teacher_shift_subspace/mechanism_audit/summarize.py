import gzip
import json
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parent
KS=[1,4,8,16,32,64]
def read(p):return json.loads(p.read_text())
def domain(g):
    states=[]
    banks={}
    for f in (0,1):
        rows=read(D/f'states_{g}_{f}.json')
        states.extend(rows)
        with gzip.open(D/f'fits_{g}_{f}.jsonl.gz','rt') as z:
            for line in z:
                r=json.loads(line)
                key=f"{r['method']}/{r['k']}/"+('prior' if r['prior'] else 'none')+f"/{r['seed']}"
                banks.setdefault(key,{})[r['i'],r['index']]=r
    n=len(states)
    assert n==160 and len(banks)==44 and all(len(b)==n for b in banks.values())
    order=[(s['i'],s['index']) for s in states]
    base=np.array([s['base'] for s in states])
    prompts=np.array([s['prompt'] for s in states])
    uniq=sorted(set(prompts))
    rng=np.random.default_rng(20261208)
    boot=rng.integers(len(uniq),size=(10000,len(uniq)))
    def clustered(x):
        return np.array([x[prompts==p].sum() for p in uniq])[boot].sum(1)
    denom=clustered(base)
    def ci(v):return np.quantile(v,[.025,.975]).tolist()
    def stats(x):
        ratios=1-x[base>0]/base[base>0]
        sim=clustered(x)
        return dict(KL=x.mean(),KL_sum=x.sum(),original_KL=base.mean(),residual=x.sum()/base.sum(),
                    E=1-x.sum()/base.sum(),ci=ci(1-sim/denom),abs_KL_ci=ci(sim/clustered(np.ones(n))),
                    state_recovery_p10_p25_p50_p75_p90=np.quantile(ratios,[.1,.25,.5,.75,.9]).tolist())
    runs={}
    main={}
    final={}
    decomps={}
    top={}
    topfinal={}
    for k in KS:
        v=np.array([s[str(k)] for s in states])
        tail=v[:,5]
        top[str(k)]=dict(**stats(tail),teacher_mass=v[:,0].mean(),student_mass=v[:,1].mean(),overlap=v[:,2].mean(),
                         baseline_components=v[:,3:].mean(0).tolist())
        topfinal[k]=tail
    for key,bank in banks.items():
        rows=[bank[i] for i in order]
        def field(k):return np.array([r[k] for r in rows])
        a=field('final')
        runs[key]=dict(**stats(a),initial=field('initial').mean(),coefficient_norm=field('norm').mean(),
            max_abs_logit_change_mean=field('maxlogit').mean(),max_abs_logit_change_max=field('maxlogit').max(),
            failed=int((~field('converged')).sum()),iterations_max=int(field('iterations').max()),seconds=field('batch_seconds_per_state').sum())
        prefix=key.rsplit('/',1)[0]
        final.setdefault(prefix,[]).append(a)
        decomps.setdefault(prefix,[]).append(field('parts').mean(0))
    final={k:np.mean(a,0) for k,a in final.items()}
    ds={k:np.mean(a,0).tolist() for k,a in decomps.items()}
    for k,a in final.items():
        rr=[r for key,r in runs.items() if key.rsplit('/',1)[0]==k]
        main[k]=dict(**stats(a),**{field:np.mean([v[field] for v in rr]) for field in ['initial','coefficient_norm','max_abs_logit_change_mean']})
    def paired(a,b):
        return dict(difference_E=(b-a).sum()/base.sum(),ci=ci(clustered(b-a)/denom),
                    difference_KL=(a-b).mean(),ci_KL=ci(clustered(a-b)/clustered(np.ones(n))))
    pairs={}
    for k in (16,64):
        for m in ('Gaussian','Joint','Student','Math','WildChat'):
            a=final[f'{m}/{k}/prior']
            pairs[f'{m}/{k}/prior-minus-none']=paired(a,final[f'{m}/{k}/none'])
            pairs[f'{m}/{k}/prior-minus-top']=paired(a,topfinal[k])
        for p in ('prior','none'):
            for a,b in [('Student','Gaussian'),('Joint','Gaussian'),('Joint','Student')]:
                pairs[f'{a}-{b}/{k}/{p}']=paired(final[f'{a}/{k}/{p}'],final[f'{b}/{k}/{p}'])
    strat={}
    fields={k:[s[k] for s in states] for k in ('Hq','Hp','n95','n99')}
    for k in (16,64):
        for j,fieldname in enumerate(('teacher_mass','student_mass','overlap')):
            fields[f'{fieldname}{k}']=[s[str(k)][j] for s in states]
    for key,arr in fields.items():
        v=np.array(arr)
        cuts=np.quantile(v,[1/3,2/3])
        ix=np.searchsorted(cuts,v,side='left')
        strat[key]=dict(cuts=cuts.tolist(),average=v.mean(),groups=[])
        for i in range(3):
            mask=ix==i
            rr=dict(n=int(mask.sum()))
            if mask.any():
                rr.update(value_range=[float(v[mask].min()),float(v[mask].max())],base=base[mask].mean(),
                          E={m:1-a[mask].sum()/base[mask].sum() for m,a in final.items()})
            strat[key]['groups'].append(rr)
    return dict(states=n,prompts=len(uniq),base=base.mean(),main=main,per_seed=runs,paired=pairs,
                strata=strat,topK=top,fit_components=ds,zero_base=int((base==0).sum()))

if __name__=='__main__':
    d={g:domain(g) for g in ('Math','WildChat')}
    (D/'results.json').write_text(json.dumps(d,ensure_ascii=False)+'\n')
