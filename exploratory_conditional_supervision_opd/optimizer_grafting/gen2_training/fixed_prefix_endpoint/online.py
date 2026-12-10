"""Extract the native online loss and its source hashes for all five runs."""
import csv
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here=Path(__file__).resolve().parent
root=here.parents[3]
gen2=Path('/mnt/data5/ForkAudit/gen2-training')
files={'adam':root/'exploratory_short_prefix_opd/training/baseline-2048/training_log.jsonl',
       'graft':here.parents[1]/'training/driver.jsonl',
       'fixed':gen2/'fixed/driver.jsonl','budget':gen2/'budget/driver.jsonl',
       'full_gram':Path('/mnt/data5/ForkAudit/head-full-gram/formal/driver.jsonl')}
labels={'adam':'AdamW','graft':'Grafting','fixed':'Fixed fusion','budget':'Fusion + budget','full_gram':'Full Gram head'}
values={}
hashes={}
for a,p in files.items():
    hashes[a]=hashlib.sha256(p.read_bytes()).hexdigest()
    records=[json.loads(l) for l in p.read_text().splitlines()]
    assert [r['step'] for r in records]==list(range(1,51))
    values[a]=[r['data']['opd/loss_token_mean'] for r in records]
    for r,value in zip(records,values[a]):
        assert value == -r['data']['critic/advantages/mean_sum_over_k']
    if a in ('fixed','budget'):
        keys=('actor/pg_loss','opd/loss_token_mean','distill/reverse_topk_surrogate',
              'distill/reverse_conditional_kl','distill/reverse_kl_full_vocab')
        out=dict(source_sha256=hashes[a],rows=[dict(step=r['step'],**{k:r['data'][k] for k in keys})
                                                for r in records])
        (here/f'training_loss_{a}.json').write_text(json.dumps(out,indent=2)+'\n')
with (here/'online.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['step',*values])
    writer.writerows((i+1,*(vs[i] for vs in values.values())) for i in range(50))
(here/'online_sources.json').write_text(json.dumps(hashes,indent=2)+'\n')
plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'opd-online-loss'})
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
for a,y in values.items():
    ax.plot(range(1,51),y,label=labels[a],lw=1.65)
ax.set(xlabel='Training step',ylabel='opd/loss_token_mean',title='Online loss on each method’s own rollouts')
ax.legend(frameon=False)
ax.grid(axis='y',alpha=.2)
fig.savefig(here/'online.svg',metadata={'Date':None})
