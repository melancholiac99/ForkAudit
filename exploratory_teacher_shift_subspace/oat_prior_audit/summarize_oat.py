import gzip,json
import numpy as np
from pathlib import Path

D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def ci(a):return np.quantile(a,[.025,.975]).tolist()
def analyze(g):
    rows=[]
    for f in (0,1):
        with gzip.open(D/f'fits_{g}_{f}.jsonl.gz','rt') as inp:
            rows.extend(map(json.loads,inp))
    failures=[r for r in rows if not r['ok']]
    mass=sum([read(D/f'mass_{g}_{f}.json') for f in (0,1)],[])
    out={'failures':failures}
    for section in ('primary','start'):
        data=[r for r in rows if (r['index']!=0)==(section=='primary')]
        keys=sorted({(r['prompt'],r['i'],r['index']) for r in data})
        n=len(keys)
        pp=np.array([k[0] for k in keys])
        names=np.unique(pp)
        indices=np.random.default_rng(20261208).integers(len(names),size=(10000,len(names)))
        def summed(x):
            per=np.array([x[pp==p].sum() for p in names])
            return per[indices].sum(1)
        norm=summed(np.ones(n))
        sec={'n':n,'prompts':len(names)}
        for mode in ['aggregate','ordinary']:
            vv={(m,k):sorted([r for r in data if r['mode']==mode and r['model']==m and r['k']==k],
                             key=lambda r:(r['prompt'],r['i'],r['index'],r['seed'])) for m in ['R1','Oat'] for k in [4,8,16,64]}
            def vals(group,col):
                rr=vv[group]
                assert len(rr)==3*n and [(r['prompt'],r['i'],r['index']) for r in rr[::3]]==keys
                return np.array([r[col] for r in rr]).reshape(n,3)
            base=vals(('R1',4),'init').mean(1)
            res={}
            for (model,k),rs in vv.items():
                initial=vals((model,k),'init').mean(1)
                end=vals((model,k),'end').mean(1)
                es=summed(end)
                res[f'{model}{k}']=dict(initial=initial.mean(),KL=end.mean(),abs_ci=ci(es/norm),
                    E_common=1-end.sum()/base.sum(),common_ci=ci(1-es/summed(base)),E_own=1-end.sum()/initial.sum(),
                    own_ci=ci(1-es/summed(initial)),state_common_p10_p50_p90=np.quantile(1-end/base,[.1,.5,.9]).tolist(),
                    seed_KL=vals((model,k),'end').mean(0).tolist(),failed=sum(not r['ok'] for r in rs),
                    failure_KL_bound=sum(r['end'] for r in rs if not r['ok'])/(3*n))
                if model=='Oat':
                    diff=end-vals(('R1',k),'end').mean(1)
                    res[f'{model}{k}'].update(paired_KL_diff=diff.mean(),paired_ci=ci(summed(diff)/norm))
            sec[mode]=res
        sel=[r for r in mass if (r['index']!=0)==(section=='primary')]
        sec['excluded_mass']={m:dict(mean=np.mean([r[m] for r in sel]),maximum=max(r[m] for r in sel)) for m in ('teacher','oat','r1')}
        out[section]=sec
    return out
if __name__=='__main__':
    (D/'results.json').write_text(json.dumps({g:analyze(g) for g in ['Math','WildChat']})+'\n')
