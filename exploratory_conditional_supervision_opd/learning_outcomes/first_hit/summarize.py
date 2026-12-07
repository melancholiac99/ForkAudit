import gzip,json,random
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
rows=[json.loads(l) for l in gzip.open(here/'events.jsonl.gz','rt')]
metrics=['hit8k','hit16k','ever','correct','lost_wrong','lost_missing','never','fallback']
arms=['Base','A','Functional','C','G','E']
rng=np.random.default_rng(20261124)
result={}
boot={}
for task in ('aime24','aime25','math500'):
    n,k=(500,2) if task=='math500' else (30,12)
    draw=rng.integers(n,size=(10000,n))
    result[task]={}
    boot[task]={}
    for arm in arms:
        arr=np.full((n,k,len(metrics)),np.nan)
        for v in rows:
            if (v['task'],v['arm'])!=(task,arm):continue
            h=v['hit'];hit=h is not None;c=v['correct'];loss=hit and not c
            q,j=v['q'],v['j']
            assert np.isnan(arr[q,j,0])
            arr[q,j]=[hit and h<=8192,hit and h<=16384,hit,c,loss and not v['missing'],loss and v['missing'],not hit,v['fallback']]
        assert np.isfinite(arr).all()
        assert (arr[:,:,2]==arr[:,:,3:6].sum(-1)).all()
        byq=arr.mean(1)
        boot[task][arm]=np.stack([col[draw].mean(1) for col in byq.T],axis=1)
        result[task][arm]=dict(zip(metrics,byq.mean(0).tolist()))
result['macro']={}
boot['macro']={}
for a in arms:
    boot['macro'][a]=(boot['aime24'][a]+boot['aime25'][a])/2
    result['macro'][a]={k:(result['aime24'][a][k]+result['aime25'][a][k])/2 for k in metrics}
for t,v in boot.items():
    for a,b in [('A','Base'),('Functional','Base'),('Functional','A'),('E','C')]:
        interval=np.percentile(100*(v[a]-v[b]),[2.5,97.5],axis=0).T
        result[t][a+'-'+b]={k:[100*(result[t][a][k]-result[t][b][k]),*ci.tolist()] for k,ci in zip(metrics,interval)}
(here/'summary.json').write_text(json.dumps(result,indent=2))
rr=random.Random(42); selected=[]
for a in arms:
    pool=[v for v in rows if v['task'].startswith('aime') and v['arm']==a and v['snippet']]
    for group,subset in [('early',[v for v in pool if v['hit']<=8192]),('lost',[v for v in pool if not v['correct']])]:
        selected.extend((group,v) for v in rr.sample(subset,min(2,len(subset))))
rr.shuffle(selected)
(here/'blind_key.json').write_text(json.dumps([{k:v[k] for k in ('arm','q','j','task')}|{'group':g} for g,v in selected]))
(here/'blind.txt').write_text('\n'.join(f'{i} '+v['snippet'].replace('\n',' ') for i,(g,v) in enumerate(selected)))
for t in ('macro','aime24','aime25','math500'):
 print(t,[(a,[round(100*result[t][a][k],2) for k in metrics]) for a in arms])
