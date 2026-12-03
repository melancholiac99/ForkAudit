"""Historic official grading, common prefix budgets and paired factorial contrasts."""
import gzip
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from train import HERE,ROOT,WORK,save,sha
from objective import ARMS

TRAJ=HERE.parent/'trajectory_audit/lambda_efficiency'
sys.path[:0]=['/mnt/data3/ForkAudit/ordinary-opd/cpu-libs',str(TRAJ)]
import measure
import summarize

MODELS=['B','R-noclip@100',*(a+'@100' for a in ARMS),'R@100','R-lambda0@100']
TASKS=('aime24','nonthinking')
EFFECTS=dict(W_given_q=(-1,1,0,0),W_given_qU=(0,0,-1,1),T_given_1=(-1,0,1,0),T_given_Q=(0,-1,0,1),
             W_main=(-.5,.5,-.5,.5),T_main=(-.5,-.5,.5,.5),interaction=(1,-1,-1,1))


def describe_cell(job):
    ds,m=job
    from fast_events import extract
    measure.events=lambda text,ends,gold: extract(text,ends,gold,measure.org,measure.cap.grade)
    measure.HERE=HERE
    raw,h=measure.org.source(ds,m)
    assert raw['seed']==1001 and raw['enable_thinking']==(ds=='aime24')
    assert raw['max_new_tokens']==(38912 if ds=='aime24' else 16384)
    assert raw['val_n']==(12 if ds=='aime24' else 2)
    dest=HERE/f'{ds}_{m}.jsonl.gz'
    stored=next((p for p in (dest,TRAJ/dest.name,HERE.parent/'ordinary_opd'/dest.name) if p.exists()),None)
    if stored is None:
        measure.cell(job);stored=dest
    with gzip.open(stored,'rt') as f:rs=[json.loads(l) for l in f]
    K=raw['val_n']
    assert len(rs)==(360 if ds=='aime24' else 1000)
    assert all(r['archive']==h and (r['q'],r['j'])==divmod(i,K) and r['correct']==r['official_budget'][-1] for i,r in enumerate(rs))
    metrics=summarize.group(rs,ds)
    metrics['natural']=sum(g['finish_reason']=='stop' for item in raw['results'] for g in item['generations'])/len(rs)
    metrics['repeat8_coverage_tokens']=sum(r['segments'][0]['cov8'] for r in rs)/sum(r['segments'][0]['n'] for r in rs)
    questions=[]
    for i in range(0,len(rs),K):
        group=rs[i:i+K]
        assert len({r['hash'] for r in group})==1
        questions.append(dict(question=group[0]['hash'],score=np.mean([r['correct'] for r in group]),
            length=np.mean([r['tokens'] for r in group]),cap=np.mean([r['cap'] for r in group]),
            missing=np.mean([r['missing'] for r in group]),wrong_to_right=np.mean([r['explicit']['wr'] for r in group]),
            right_to_wrong=np.mean([r['explicit']['rw'] for r in group]),
            repeat8=np.mean([r['segments'][0]['cov8']/r['segments'][0]['n'] for r in group]),
            budget=np.mean([r['official_budget'] for r in group],axis=0).tolist(),
            hit=np.mean([[r['explicit']['first_right'] is not None and r['explicit']['first_right']<=b for b in measure.BUDGET[ds]] for r in group],axis=0).tolist()))
    return ds,m,dict(metrics=metrics,questions=questions,archive_sha256=h,metrics_sha256=sha(stored))


def factor(cells):
    ordered=[cells[m]['questions'] for m in MODELS[1:5]]
    ids=[q['question'] for q in ordered[0]];n=len(ids)
    assert all([q['question'] for q in c]==ids for c in ordered)
    rng=np.random.default_rng(20261124);idx=rng.integers(0,n,(10000,n))
    weights=np.zeros((len(idx),n),np.int16)
    np.add.at(weights,(np.arange(len(idx))[:,None],idx),1)
    out={}
    for field in ('score','length','cap','missing','wrong_to_right','right_to_wrong','repeat8','budget','hit'):
        data=np.asarray([[r[field] for r in rows] for rows in ordered])
        scale=100. if field in ('score','cap','missing','repeat8','budget','hit') else 1.
        out[field]={}
        for label,coefs in EFFECTS.items():
            values=np.tensordot(coefs,data,axes=1)*scale
            samples=(weights@values)/n
            out[field][label]=dict(estimate=values.mean(0).tolist(),ci95=np.quantile(samples,[.025,.975],axis=0).tolist())
    return out


def analyze(jobs):
    if not jobs:return {}
    with ProcessPoolExecutor(max_workers=min(4,len(jobs)),initializer=measure.init) as pool:
        return {(ds,m):r for ds,m,r in pool.map(describe_cell,jobs)}


def main():
    jobs=[(ds,m) for ds in TASKS for m in MODELS]
    cells=analyze(jobs)
    report=['# OPSD position weights and teacher targets','','Single training seed (42). Intervals use paired whole-question bootstrap; all four training rules are on-policy.',
            '','|Task|Model|Accuracy|Mean tokens|Median|P95|Capped|Missing|Tokens per correct|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    final={};per={}
    sys.path.append("/mnt/data3/ForkAudit/orth-plot-libs")
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for i,ds in enumerate(TASKS):
        task={m:cells[ds,m] for m in MODELS}
        budgets=measure.BUDGET[ds]
        effects=factor(task)
        final[ds]=dict(models={},effects=effects,budgets=budgets)
        per[ds]={}
        for m,cell in task.items():
            k=cell['metrics']; final[ds]['models'][m]={a:b for a,b in cell.items() if a!='questions'};per[ds][m]=cell['questions']
            report.append(f"|{ds}|{m}|{k['accuracy']:.2%}|{k['length']['mean']:.0f}|{k['length']['p50']:.0f}|{k['length']['p95']:.0f}|{k['cap']:.2%}|{k['missing']:.2%}|{k['tokens_per_correct']:.0f}|")
            for ax,v in zip(axes[i],(k['budget'],k['explicit']['by_budget'])):
                ax.plot(budgets,100*np.asarray(v),marker='.',label=m)
        for ax,title in zip(axes[i],('Official final answer','Ever observed correct candidate')):
            ax.set(title=f'{ds}: {title}',xlabel='Archived generation token budget',ylabel='Percent')
            ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.savefig(HERE/'budget_curves.png',dpi=145);plt.close(fig)
    report+=['','![Accuracy and cumulative correct candidates at each budget](budget_curves.png)','',
             '|Paired accuracy effect (pp)|AIME24 thinking|MATH-500 nonthinking|','|---|---:|---:|']
    for label in EFFECTS:
        vals=[final[d]['effects']['score'][label] for d in TASKS]
        report.append('|'+label+'|'+ '|'.join(f"{v['estimate']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]" for v in vals)+'|')
    audits={};probe={}
    for state in ('Base','R@100'):
        audits[state]=[json.loads((WORK/f'audit-{state}-{k}.json').read_text()) for k in range(1,6)]
    save(HERE/'parameter_gradients.json',audits)
    for arm in ARMS:
        probe[arm]=json.loads((WORK/f'probe-{arm}@100.json').read_text())
    save(HERE/'fixed_probe.json',probe)
    report+=['','## LoRA loss gradients','','Five matched 32-response batches at each checkpoint; bucket projections use the first batch. Ratios below are descriptive averages over batches.',
             '','|State|Removed / retained L2|Cos(retained,removed)|Cos(full,retained)|Max relative additivity error|Q<.25 positions|Q<.25 signed projection|','|---|---:|---:|---:|---:|---:|---:|']
    for state,rs in audits.items():
        metrics=[a['global_metrics'] for a in rs];first=rs[0];b=first['buckets']
        report.append(f"|{state}|{np.mean([v['removed_to_retained'] for v in metrics]):.3f}|{np.mean([v['retained_removed_cosine'] for v in metrics]):.3f}|{np.mean([v['full_retained_cosine'] for v in metrics]):.3f}|{max(v['identity_relative_error'] for v in metrics):.4f}|{b['[0,.25)'][0]/sum(x[0] for x in b.values()):.2%}|{metrics[0]['bins']['[0,.25)']['signed_projection']:.3f}|")
    report+=['','Budget curves rescore the same generated answers after truncation. Layer statistics, signed bucket projections, row counts and teacher/checkpoint fingerprints accompany this report. AdamW counterfactual steps were optional and omitted. Existing comparisons use one training seed; uncertainty across training seeds is unmeasured.']
    report+=['','## Mechanism and budget','']
    for ds in TASKS:
        effects=final[ds]['effects']
        w,t=(effects['score'][name] for name in ('W_given_q','T_given_1'))
        def fmt(x):
            return f"{x['estimate']:+.2f} pp [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]"
        report.append(f"On {ds}, changing only the position weight relative to Noclip gave {fmt(w)}. Changing only the teacher target gave {fmt(t)}. The interaction was {fmt(effects['score']['interaction'])}.")
        for field in ('W_main','T_main'):
            x=effects['budget'][field]
            report.append(f"The {field} accuracy effect at the shortest archived budget was {x['estimate'][0]:+.2f} pp [{x['ci95'][0][0]:+.2f}, {x['ci95'][1][0]:+.2f}], compared with {fmt(effects['score'][field])} at the full budget.")
        report.append('')
    supported=[ds for ds in TASKS if final[ds]['effects']['score']['W_given_q']['ci95'][0]>0]
    report.append('Weight-only improved on its full-FKL control with a positive paired lower bound in '+(', '.join(supported) if supported else 'neither evaluation')+'. '
                  'A position-shuffle follow-up would address the value of assigning each weight to its specific position. These two runs also change the overall gradient magnitude and the subsequent on-policy rollouts.')
    report+=['','## Fixed-prefix comparison','','|Model|Content positions|Entropy (nat)|Teacher FKL (nat)|Teacher top-1 agreement|','|---|---:|---:|---:|---:|']
    for arm,x in probe.items():
        v=x['metrics']['content']
        report.append(f"|{arm}|{v['positions']}|{v['entropy']:.4f}|{v['teacher_KL']:.4f}|{v['teacher_top1_agreement']:.2%}|")
    report+=['','The LoRA audit measures aggregate gradients before optimizer preconditioning. The signed projections describe alignment with the full batch gradient. Loss of alignment alone does not establish harm to accuracy.']
    save(HERE/'per_question.json',per)
    save(HERE/'final.json',dict(tasks=final,training='training.json',parameter_audit='parameter_gradients.json',fixed_probe='fixed_probe.json'))
    (HERE/'REPORT.md').write_text('\n'.join(report)+'\n')
if __name__=='__main__':main()
