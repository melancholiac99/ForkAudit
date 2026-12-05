"""Check design coverage and recompute every main recovery cell from the sparse rows."""
from collections import defaultdict
import gzip,json,math
from pathlib import Path
D=Path(__file__).resolve().parent
load=lambda name:json.loads((D/name).read_text())
x=load('inputs.json'); y=load('real_prefixes.json'); results=load('results.json')['matrix']
rows=[json.loads(l) for l in gzip.open(D/'states.jsonl.gz','rt')]
seen=set(); sums=defaultdict(lambda:[0.,0.]); n=defaultdict(int)
for r in rows:
    q,k,h,g,a=[r[i] for i in ('question','kind','prefix','group','anchor')]
    uid=q,h,g,a
    assert uid not in seen;seen.add(uid)
    assert min(r['transfer'],r['base'])>=-1e-12 and math.isfinite(r['transfer']+r['base'])
    if k=='P3':assert r['depth'] in y[q]['depths']
    else:assert x['prefixes'][h]['kind']==k
    donors=x['donors'][q].get(g)
    if donors:assert a in donors
    w=1/len(donors) if donors else 1
    v=sums[g+'/'+k];v[0]+=w*r['base'];v[1]+=w*r['transfer']
    n[g+'/'+k]+=w
for cell,(base,tr) in sums.items():
    m=results[cell]
    assert abs(base-m['sum_base'])<1e-8 and abs(tr-m['sum_transfer'])<1e-8
    assert abs(1-tr/base-m['E'])<1e-9
    klass=cell.split('/')[1]
    exp={'P0':32,'P1':256,'P2':256,'P3':sum(len(v['depths']) for v in y.values())}[klass]
    assert n[cell]==m['states']==exp
    assert m['ci'][0]<=m['ci'][1]
assert set(sums)==set(results) and len(sums)==38
assert all(abs(results['Self/'+k]['E']-1)<1e-10 and abs(results['Zero/'+k]['E'])<1e-10 for k in ['P0','P1','P2','P3'])
assert x['prompts']['native']['ids']==[151646,151644,151645,151648,198] and x['prompts']['paper']['ids']==[151646,151644,151648,198]
print('Verified',len(rows),'anchor-state rows,',len(sums),'cells')
