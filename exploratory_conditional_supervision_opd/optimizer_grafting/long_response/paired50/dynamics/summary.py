"""Join paired50 checkpoints to independently scored panel and evaluation receipts."""
import csv,json
from extract import HERE,plt
runs=list(csv.DictReader((HERE/'online.csv').open()))
tests=json.loads((HERE/'test_compute.json').read_text())
fig,axes=plt.subplots(2,2,figsize=(10,7))
table=[]
for name,tag,folder in [('AdamW','adam','adam25'),('Grafting','graft','graft50')]:
 prev_gain=prev_path=0.
 points=[]
 for step in (25,50):
    r=next(x for x in runs if x['arm']==name and int(x['step'])==step)
    fixed=json.loads((HERE/f'fixed-{tag}-{step}.json').read_text())
    mean=lambda k:sum(x[k] for x in fixed)/sum(x['tokens'] for x in fixed)
    gain=mean('frozen_A_gain_sum');path=float(r['path_length'])
    ev=[tests[f'{folder}/{step}/{y}'] for y in ('aime24','aime25')]
    budgets=sorted(map(int,ev[0]['accuracy_at_budget']))
    acc=[sum(t['accuracy_at_budget'][str(k)] for t in ev)/2 for k in budgets]
    points.append((step,float(r['step_gpu_hours_cumulative']),int(r['cumulative_tokens']),acc[-1],gain))
    table.append(dict(arm=name,step=step,entropy=mean('entropy_sum'),base_entropy=mean('base_entropy_sum'),
       kl_to_base=mean('kl_to_base_sum'),gain=gain,interval_gain_per_path=(gain-prev_gain)/(path-prev_path)))
    prev_path=path;prev_gain=gain
    axes[1,1].plot(budgets,acc,'o-',label=f'{name}@{step}')
 for ax,k in [(axes[0,0],1),(axes[0,1],2)]:
    ax.plot([x[k] for x in points],[x[3] for x in points],'o-',label=name)
 axes[1,0].plot([0,25,50],[0]+[x[4] for x in points],'o-',label=name)
for ax,x,y in zip(axes.flat,['Step GPU-hours','Response tokens','Step','Inference token budget'],
                  ['AIME accuracy','AIME accuracy','Fixed Base surrogate gain','AIME accuracy']):
 ax.set(xlabel=x,ylabel=y);ax.legend()
fig.tight_layout();fig.savefig(HERE/'efficiency.png',dpi=150)
(HERE/'checkpoint_summary.json').write_text(json.dumps(table,indent=2))
