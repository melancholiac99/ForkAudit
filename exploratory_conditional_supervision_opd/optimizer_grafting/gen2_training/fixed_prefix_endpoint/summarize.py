"""Compare endpoint gains on identical questions using the learning curve bootstrap."""
from pathlib import Path
import hashlib
import json
import numpy as np

here = Path(__file__).resolve().parent
ref = here.parents[1]/'input_geometry/onpolicy/learning_curve/curve-50.json'
rows = {'graft':json.loads(ref.read_text())['graft']}
ids = [v['qid'] for v in rows['graft']]
assert len(ids)==len(set(ids))==32
panel_hashes = set()
for arm in ('adam','fixed','budget'):
    receipt = json.loads((here/f'{arm}.json').read_text())
    assert receipt['arm']==arm and receipt['step']==50
    assert receipt['reference_sha256']==hashlib.sha256(ref.read_bytes()).hexdigest()
    panel_hashes.add(receipt['panel_sha256'])
    rows[arm] = receipt['rows']
    assert [v['qid'] for v in rows[arm]]==ids
assert len(panel_hashes)==1
draws = np.random.default_rng(42).integers(32,size=(10000,32))
summary = {}
for metric in ('gain','teacher_kl_gain','kl'):
    x = {a:np.array([r[metric] for r in data]) for a,data in rows.items()}
    assert all(np.isfinite(v).all() for v in x.values())
    diffs = {}
    for left,right in [('adam','graft'),('fixed','graft'),('budget','graft'),('budget','fixed')]:
        d = x[left]-x[right]
        diffs[f'{left}-{right}'] = dict(mean=d.mean(),positive=int((d>0).sum()),
            paired_95=np.quantile(d[draws].mean(1),[.025,.975]).tolist())
    summary[metric] = dict(means={a:v.mean() for a,v in x.items()},differences=diffs)
# Convert gain over Base into the original clipped loss on this fixed reference.
mid = json.loads((here/'adam25.json').read_text())
assert mid['step']==25 and mid['arm']=='adam' and mid['panel_sha256'] in panel_hashes
assert ids == [r['qid'] for r in mid['base_loss_per_question']] == [r['qid'] for r in mid['rows']]
origins = np.array([r['loss'] for r in mid['base_loss_per_question']])
def losses(data):
    assert [r['qid'] for r in data]==ids
    return origins-np.array([r['gain'] for r in data])
points = {0:{'base':origins}}
for s in (5,10,25,50):
    path = ref.with_name(f'curve-{s}.json')
    receipt = json.loads(path.read_text())
    points[s] = {arm:losses(receipt[key]) for arm,key in [('graft','graft'),('full_gram','full')]}
    if s==25:
        assert mid['reference_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
        points[s]['adam'] = losses(mid['rows'])
    if s==50:
        points[s].update({a:losses(rows[a]) for a in ('adam','fixed','budget')})
import csv
with (here/'fixed_prefix.csv').open('w',newline='') as f:
    writer = csv.writer(f)
    writer.writerow(('step','arm','qid','loss'))
    for s,methods in points.items():
        for a,vals in methods.items():
            writer.writerows((s,a,q,v) for q,v in zip(ids,vals))
summary['fixed_loss_means'] = {s:{a:float(vals.mean()) for a,vals in methods.items()} for s,methods in points.items()}
(here/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'common-prefix-opd'})
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
for a,label in [('adam','AdamW'),('graft','Grafting'),('full_gram','Full Gram head'),('fixed','Fixed fusion'),('budget','Fusion + budget')]:
    xs=[s for s in points if s and a in points[s]]
    ys=[points[s][a].mean() for s in xs]
    if len(xs)>1:
        xs=[0,*xs]
        ys=[origins.mean(),*ys]
    ax.plot(xs,ys,marker='o',label=label)
ax.set(xlabel='Training step',ylabel='Mean frozen native A loss',xticks=[0,5,10,25,50],title='Same Base prefixes, candidates and teacher feedback')
ax.legend(frameon=False)
ax.grid(axis='y',alpha=.2)
fig.savefig(here/'fixed_prefix.svg',metadata={'Date':None})
