from pathlib import Path
import json, numpy as np, hashlib
from results import fixed_ci
root=Path(__file__).resolve().parent
def read(f):return json.loads((root/f).read_text())
panel=read('panel.json')
keys=[(x['qid'],len(x['answer'])) for x in panel]
assert len(set(q for q,n in keys))==32 and sum(n for q,n in keys)==44686
rows={};table={};pairs={}
arms=['adam','momentum','graft']
for step in (0,10,25):
    for a in (arms if step else ['base']):
        k=f'{a}_{step}' if step else 'base'
        data=read(k.replace('_','-')+'-fixed.json')[k]
        assert [(x['qid'],x['tokens']) for x in data]==keys
        rows[k]=data
        t={f:sum(x[f+'_sum'] for x in data)/44686 for f in ('loss','entropy','nll','kl_to_base')}
        t.update(fixed_ci(rows['base'],data))
        if step:
            trajectory=read(f'{a}-formal/trajectory.json')[:step]
            d=sum(r['update'] for r in trajectory)
            assert abs(d-trajectory[-1]['distance'])<1e-10
            t.update(distance=d,efficiency=t['improvement']/d)
            for b in arms[:arms.index(a)]:
                pairs[k+'_vs_'+b]=fixed_ci(rows[f'{b}_{step}'],data)
        table[k]=t
        print(k,*[round(x,7) for x in (t['loss'],t['improvement'],t.get('efficiency',0),t['entropy'],t['kl_to_base'])])
print(pairs)
(root/'fixed-summary.json').write_text(json.dumps(dict(panel_sha256=hashlib.sha256((root/'panel.json').read_bytes()).hexdigest(),results=table,paired_improvement=pairs),indent=2,allow_nan=False)+'\n')
