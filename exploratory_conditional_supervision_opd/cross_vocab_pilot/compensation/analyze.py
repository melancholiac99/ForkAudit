"""Summarize paired actual changes on independent questions and publish compact evidence."""
from collections import defaultdict
import platform
import numpy as np
import torch
from design import HERE, WORK, SEED, STUDENT, digest, read, save
from run_step import ARMS


def summary(values,question):
    groups=defaultdict(list)
    for q,v in zip(question,values):groups[q].append(v)
    x=np.array([np.mean(v) for v in groups.values()])
    rng=np.random.default_rng(SEED)
    lo,hi=np.quantile(rng.choice(x,(10000,len(x)),replace=True).mean(axis=1),[.025,.975])
    return dict(mean=float(x.mean()),ci=[float(lo),float(hi)],positive=int((x>0).sum()),questions=len(x))


def main():
    d=read(WORK/'design.json');t=read(WORK/'teacher.json');u=read(WORK/'updates.json')
    assert u['design']==t['design']==digest(WORK/'design.json')
    assert u['teacher']==digest(WORK/'teacher.json')
    q=np.array(t['margin']);base=np.array(u['base']);before=abs(q-base)
    cases=d['pairs'];ids=np.array([r['qid'] for r in cases])
    assert len(q)==len(base)==len(cases)
    signed=q-base
    stats={'base_error':summary(before,ids),'arms':{},'paired':{},'by_direction':{}}
    rows=[{k:r[k] for k in ['qid','a','x','y','m','k']} for r in cases]
    for i,r in enumerate(rows):
        r.update(teacher=float(q[i]),base=float(base[i]))
    for mode in ('raw','matched'):
        gains={}
        for arm in ARMS:
            margins=np.array(u['arms'][arm][mode])
            assert margins.shape==q.shape and np.isfinite(margins).all()
            gain=before-abs(q-margins)
            gains[arm]=gain
            stats['arms'].setdefault(arm,{})[mode]=summary(gain,ids)
            for i,r in enumerate(rows):r[f'{arm}_{mode}']=float(margins[i])
            if mode=='matched':
                stats['by_direction'][arm]={}
                for name,mask in [('raise_observed',signed>0),('lower_observed',signed<0),('base_within_10_to_1',abs(base)<=np.log(10))]:
                    if mask.any():
                        stats['by_direction'][arm][name]=dict(pairs=int(mask.sum()),**summary(gain[mask],ids[mask]))
                # Out-of-question scalar slope for the change in the student's log-odds.
                adjusted=margins.copy()
                for qid in np.unique(ids):
                    out=ids!=qid
                    denom=base[out]@base[out]
                    slope=(base[out]@(margins[out]-base[out]))/denom if denom>0 else 0.
                    adjusted[~out]-=slope*base[~out]
                stats['by_direction'][arm]['temperature_adjusted']=summary(before-abs(q-adjusted),ids)
        stats['paired'][mode]={a+' minus '+b:summary(gains[a]-gains[b],ids)
                               for a,b in [('Strict','Mismatch'),('Combined','Strict')]}
    stats['norms']={k:{n:v for n,v in x.items() if n not in ('raw','matched')} for k,x in u['arms'].items()}
    stats['device']={'teacher':t['device'],'student':u['device']}
    stats['dtype']='float32'
    save(HERE/'results.json',stats)
    save(HERE/'pairs.json',rows)
    save(HERE/'training_scores.json',u['training'])
    save(HERE/'provenance.json',dict(previous_report_commit='28eaeddeefce9b685d128a771b6bac3ea0d9d53e',
        torch=torch.__version__,python=platform.python_version(),seed=SEED,
        code={p.name:digest(p) for p in sorted(HERE.glob('*.py'))},
        scores={f:digest(WORK/f) for f in ('design.json','teacher.json','updates.json')},
        sources=read(HERE/'design_manifest.json')['sha256']))
    print(stats,flush=True)


if __name__=='__main__':
    main()
