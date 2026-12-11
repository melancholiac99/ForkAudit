"""Compare native online response-token means at matched training steps."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
here=Path(__file__).resolve().parent
runs=[('AdamW',here.parents[2]/'exploratory_short_prefix_opd/training/baseline-2048'),('Grafting',Path('/mnt/data4/ForkAudit/graft-A/formal')),('Global Momentum',Path('/root/.local/share/ForkAudit/momentum-pilot10'))]
fig,ax=plt.subplots(figsize=(7,4))
rows=[]
for label,root in runs:
    x=[json.loads(l) for l in (root/('training_log.jsonl' if label=='AdamW' else 'driver.jsonl')).read_text().splitlines()][:10]
    steps=[r['step'] for r in x];assert steps==list(range(1,11))
    loss=[r['data']['opd/loss_token_mean'] for r in x]
    ax.plot(steps,loss,'o-',label=label)
    rows.extend(zip([label]*10,steps,loss))
ax.set(xlabel='Training step',ylabel='Online OPD loss (response-token mean)',xticks=range(1,11),title='Short-response OPD (2048 tokens), one run per method')
ax.legend();ax.grid(alpha=.22);fig.tight_layout();fig.savefig(here/'loss10.png',dpi=160)
with (here/'loss10.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['arm','step','opd/loss_token_mean']);w.writerows(rows)
