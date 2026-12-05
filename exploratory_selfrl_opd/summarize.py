"""Require the frozen matrix and verified shards before writing outcome and cost curves."""
import gzip,json
from pathlib import Path
import numpy as np
from assets import ROOT
from benchmark import TASKS,MODELS,questions
from receipts import sha

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out={};index={}
    for state in MODELS:
        out[state]={}
        for ds in (('aime24',) if state=='50' else TASKS):
            k=2 if ds=='math500' else 12;n=len(questions(ds))
            records=[]
            for lane in range(4):
                f=ROOT/'evaluation'/state/ds/f'{lane}.jsonl.gz'
                receipt=json.loads(f.with_suffix('.receipt.json').read_text())
                assert sha(f)==receipt['sha256']
                index[str(f)]=receipt
                with gzip.open(f,'rt') as src:records+= [json.loads(l) for l in src]
            assert sorted((r['question'],r['sample']) for r in records)==[(i,j) for i in range(n) for j in range(k)]
            assert all(r['finish'] in ('stop','length') for r in records)
            def mean(vals):return float(np.mean(vals))
            out[state][ds]=dict(accuracy=mean([r['correct'] for r in records]),length=mean([r['length'] for r in records]),
                natural=mean([r['finish']=='stop' for r in records]),cap=mean([r['finish']=='length' for r in records]),
                missing=mean([not r['answer'] for r in records]),budget={b:mean([r['budget_accuracy'][b] for r in records]) for b in records[0]['budget_accuracy']})
        if state!='50':out[state]['macro']=mean([out[state][ds]['accuracy'] for ds in TASKS[:3]])
    (ROOT/'evaluation/index.json').write_text(json.dumps(index,indent=2))
    (ROOT/'evaluation/summary.json').write_text(json.dumps(out,indent=2))
    fig,axes=plt.subplots(2,2,constrained_layout=True)
    for ax,ds in zip(axes.flat,TASKS):
        for state in MODELS:
            if ds not in out[state]:continue
            x=out[state][ds]['budget'];ax.plot(list(map(int,x)),list(x.values()),label=state)
        ax.set(title=ds,xlabel='Archived token budget',ylabel='Avg@N');ax.legend(fontsize=6)
    fig.savefig(ROOT/'evaluation/budgets.png');plt.close(fig)
    logs=[json.loads(l) for l in (ROOT/'formal/training_log.jsonl').read_text().splitlines()]
    steps={r['step']:r['data'] for r in logs if 'actor/grad_norm' in r['data']}
    assert sorted(steps)==list(range(1,301))
    fig,axes=plt.subplots(1,2,constrained_layout=True)
    steps=dict(sorted(steps.items()))
    axes[0].plot(list(steps),[r['distill/reverse_topk_surrogate'] for r in steps.values()]);axes[0].set(xlabel='Optimizer step',ylabel='Top-16 OPD score')
    for ds in TASKS:
        states=[s for s in ('B','50','100','200','300') if ds in out[s]]
        axes[1].plot([0 if s=='B' else int(s) for s in states],[out[s][ds]['accuracy'] for s in states],marker='.',label=ds)
    axes[1].set(xlabel='Optimizer step',ylabel='Avg@N');axes[1].legend()
    fig.savefig(ROOT/'evaluation/training.png');plt.close(fig)
    print(json.dumps({s: v.get('macro') for s,v in out.items()}))
if __name__=='__main__':main()
