"""Combine nested subsets; bootstrap the same held-out questions across all arms."""
from pathlib import Path
import json
import numpy as np
from panel import OUT
p=Path(__file__).resolve().parent
q,b=[json.loads((OUT/f).read_text()) for f in ('quarters.json','results.json')]
assert q['qids']==b['qids'] and q['held_lengths']==b['held_lengths'] and len(q['qids'])==32
assert q['tokens']['Q0']+q['tokens']['Q1']==b['tokens']['A']
assert q['tokens']['Q2']+q['tokens']['Q3']==b['tokens']['B']
n=np.array(q['held_lengths']); draws=np.random.default_rng(7128).integers(32,size=(10000,32))
def stats(x):
    assert x.shape==(32,) and np.isfinite(x).all()
    return [x.sum()/n.sum(),*np.percentile(x[draws].sum(1)/n[draws].sum(1),[2.5,97.5])]
gaps={}; report={}
for size,d,keys in [(32,q,q['tokens']),(64,b,'AB'),(128,b,'C')]:
    m={a:np.mean([d['rows'][k+'_'+a] for k in keys],axis=0) for a in ('adam','graft')}
    gaps[size]=m['graft']-m['adam']
    report[str(size)]={a:stats(x) for a,x in m.items()} | {'gap':stats(gaps[size])}
for i,j in [(32,64),(64,128),(32,128)]:
    report[f'{j}-{i}']=stats(gaps[j]-gaps[i])
np.testing.assert_allclose(report['128-64'],b['interaction'])
(p/'quarters.json').write_bytes((OUT/'quarters.json').read_bytes())
tmp=p/'batch_curve.tmp';tmp.write_text(json.dumps(report,indent=2));tmp.replace(p/'batch_curve.json')
