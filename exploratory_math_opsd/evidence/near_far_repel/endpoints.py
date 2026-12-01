"""Registered AIME24 paired contrasts and offline trajectory descriptions."""
import gzip
import json
import os
import subprocess
import sys
import numpy as np
from train import HERE,ROOT,WORK,link,save,sha
from monitoring import ARMS,collect
from launch import evaluate,read
sys.path.insert(0,str(HERE.parent/'fc_opd_fkl'))
from publish import milestone
TRAJ=HERE.parent/'trajectory_audit/lambda_efficiency'

def main():
    collect(True);collect()
    milestone(HERE,'Archive Near and Far training logs and gradient budgets',
              ['first_batch.json','training_windows.json',*[p.name for p in HERE.glob('*-train.log.gz')],*[p.name for p in HERE.glob('*-stats-*.gz')]])
    jobs=[subprocess.Popen([sys.executable,str(HERE/'fixed.py'),str(i)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i))) for i in range(4)]
    assert [job.wait() for job in jobs]==[0]*4
    states=[f'{arm}@{k}' for arm in ARMS for k in (100,200)]
    probe={m:read(WORK/f'probe-{m}.json') for m in states}
    save(HERE/'fixed_probe.json',probe)
    milestone(HERE,'Measure fixed-prefix distributions at all four endpoints',['fixed_probe.json'])
    sys.path.insert(0,'/mnt/data3/ForkAudit/ordinary-opd/cpu-libs')
    sys.path.insert(0,str(TRAJ))
    import measure,summarize
    measure.HERE=HERE;measure.init()
    models=['B','R@100','R-extension@200','R-lambda0@100',*states,'R-lambda0@200']
    counts={};data={};receipts={};question_ids=None
    for model in models:
        alias=ROOT/'run/evaluation'/model
        if not alias.exists():link(alias,WORK/'evaluation'/model)
        receipt=evaluate(ROOT,os.environ.copy(),model,'aime24',1001)
        receipts[model]=receipt
        if model in states:
            arm,step=model.split('@')
            assert receipt['adapter_sha256']==read(WORK/arm/'trained.json')['adapters'][step]
        elif model=='R-lambda0@200':
            assert receipt['adapter_sha256']==read(ROOT/'run/R-lambda0/extended.json')['adapters']['200']
        metric=f'aime24_{model}.jsonl.gz'
        archive=next((p for p in (TRAJ/metric,HERE.parent/'ordinary_opd'/metric,HERE/metric) if p.exists()),None)
        if archive is None:measure.cell(('aime24',model));archive=HERE/metric
        with gzip.open(archive,'rt') as fp:rows=list(map(json.loads,fp))
        assert len(rows)==360 and all(x['archive']==receipt['sha256'] for x in rows)
        qids=[x['hash'] for x in rows[::12]]
        if question_ids is None:question_ids=qids
        assert qids==question_ids and len(set(qids))==30
        assert all((x['hash'],x['j'])==(qids[i//12],i%12) for i,x in enumerate(rows))
        counts[model]=np.array([int(x['correct']) for x in rows]).reshape(30,12).sum(1)
        difficulty=counts['B']
        sums=summarize.group(rows,'aime24')
        sums['difficulty']={s:summarize.group([x for i,x in enumerate(rows) if mask[i//12]],'aime24')
                            for s,mask in [('hard',difficulty<=3),('mid',(difficulty>=4)&(difficulty<=8)),('easy',difficulty>=9)]}
        hits=[x['explicit']['first_right'] for x in rows if x['explicit']['first_right'] is not None]
        sums['first_correct_by_16384']=sum(h<=16384 for h in hits)
        sums['first_correct_after_16384']=sum(h>16384 for h in hits)
        data[model]=sums
        save(HERE/'per_question.json',{'question_sha256':qids,'correct_out_of_12':{k:v.tolist() for k,v in counts.items()}})
        milestone(HERE,f'Archive AIME24 scores for {model}',['per_question.json']+([metric] if archive.parent==HERE else []))
    idx=np.random.default_rng(20261124).integers(0,30,(10000,30))
    def interval(v):
        pp=v*(100/12)
        return dict(pp=pp.mean(),ci95=np.percentile(pp[idx].mean(1),[2.5,97.5]).tolist())
    comparisons={m+' minus '+ref:interval(counts[m]-counts[ref]) for m in states for ref in models if ref!=m}
    effects={}
    for k in (100,200):
        b,n,f,r=[counts[m] for m in (f'R-lambda0@{k}',f'{ARMS[0]}@{k}',f'{ARMS[1]}@{k}','R@100' if k==100 else 'R-extension@200')]
        effects[k]={key:interval(x) for key,x in [('Near_given_no_Far',n-b),('Near_given_Far',r-f),('Far_given_no_Near',f-b),('Far_given_Near',r-n),('interaction',r-n-f+b)]}
    accuracy={m:interval(v) for m,v in counts.items()}
    save(HERE/'final.json',dict(accuracy=accuracy,effects=effects,comparisons=comparisons,summaries=data,
        budgets=measure.BUDGET['aime24'],receipts=receipts,training={arm:read(WORK/arm/'trained.json') for arm in ARMS}))
    lines=['# Near/Far explicit repulsion','','AIME24 thinking, 30 paired questions × 12 samples, one training seed. Absolute scores and paired effects in percentage points.','',
           '|Model|Accuracy [95% CI]|Mean tokens|Tokens per correct|Missing|Cap|','|---|---:|---:|---:|---:|---:|']
    for model,s in data.items():
        lo,hi=accuracy[model]['ci95']
        lines.append(f"|{model}|{100*s['accuracy']:.2f} [{lo:.2f}, {hi:.2f}]|{s['length']['mean']:.0f}|{s['tokens_per_correct']}|{s['missing']:.1%}|{s['cap']:.1%}|")
    lines+=['','|Effect|Step|Difference [95% CI]|','|---|---:|---:|']
    for k,table in effects.items():
        for key,v in table.items():
            lo,hi=v['ci95'];lines.append(f"|{key}|{k}|{v['pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]|")
    for arm in ARMS:
        v=comparisons[f'{arm}@200 minus {arm}@100']
        lines.append(f"\n{arm} 200 minus 100: {v['pp']:+.2f} pp, 95% interval {v['ci95']}.")
    lines+=['','Full budget curves, correction events and difficulty strata are in final.json. Compare local logit budgets in training_windows.json and matched-prefix distributions in fixed_probe.json. Estimates include changes to on-policy rollouts and update magnitude.']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    milestone(HERE,'Report Near and Far repulsion factorial contrasts on AIME24',['REPORT.md','final.json'])
if __name__=='__main__':main()
