"""Summarize all supervised positions; run the registered endpoint with historical controls."""
import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
from train import HERE,OUT,ROOT,WORK,link
from objective import FIELDS
from launch import evaluate,read,save,sha

ARM='R-MassOnly@100'
CONTROLS=('B','R-noclip@100','R-lambda0@100','R-lambda05@100','R@100','R-lambda15@100')
TRAJ=HERE.parent/'trajectory_audit/lambda_efficiency'


def describe(x):
    data=dict(positions=len(x))
    if not len(x): return data
    h={k:x[:,i] for i,k in enumerate(FIELDS)}
    for k in ('has','size_A','p_A','q_A','entropy','full_kl','clipped_kl','conditional_kl'):
        data[k+'_mean']=float(h[k].mean(dtype='f8'))
    c=h['cos_defined']>0
    data['cos']=float(h['cos'][c].mean()) if c.any() else None
    for k in ('migration_error','zero_sum_error','original_error'):
        data['max_'+k]=float(h[k].max())
    for num,den in [('v_l1','g_l1'),('v_l2','g_l2'),('new_l2','old_l2')]:
        n=float(h[num].sum(dtype='f8')); d=float(h[den].sum(dtype='f8'))
        data[num+'_sum']=n; data[den+'_sum']=d
        data[num+'_over_'+den]=n/d if d else None
    valid=h['ratio_defined']>0
    data['norm_ratio_undefined']=int((~valid).sum())
    data['ratio_p50_p90_p99_max']=np.percentile(h['ratio'][valid],[50,90,99,100]).tolist() if valid.any() else []
    return data


def monitoring():
    rows=[json.loads(l) for r in range(4) for l in (OUT/f'stats-{r}.jsonl').read_text().splitlines()]
    def pack(x,g):
        total=sum(v['stop']+v['length'] for v in g)
        return dict(all=describe(x),nonempty=describe(x[x[:,0]>0]),mean_length=sum(v['generated_tokens'] for v in g)/total,
                    natural=sum(v['stop'] for v in g)/total,cap=sum(v['length'] for v in g)/total)
    steps={}; windows={}; pending=[]; gen=[]
    for k in range(1,101):
        sub=[r for r in rows if r['step']==k]
        assert len(sub)==8 and sum(r['stop']+r['length'] for r in sub)==32
        parts=[]
        for rank in range(4):
            for micro in range(2):
                with np.load(OUT/f'positions-{k}-{rank}-{micro}.npz') as z:parts.append(z['records'])
        x=np.concatenate(parts)
        assert len(x)==sum(r['positions'] for r in sub)
        steps[k]=pack(x,sub)
        pending.append(x); gen.extend(sub)
        if k%25==0:
            windows[k]=pack(np.concatenate(pending),gen); pending=[];gen=[]
    return dict(steps=steps,windows=windows)


def endpoint():
    link(ROOT/'run/evaluation'/ARM,WORK/'evaluation')
    rec=evaluate(ROOT,dict(os.environ),ARM,'aime24',1001)
    assert rec['adapter_sha256']==read(OUT/'trained.json')['adapters']['100']
    sys.path.insert(0,str(WORK.parent/'ordinary-opd/cpu-libs'))
    sys.path.insert(0,str(TRAJ))
    import measure
    import summarize
    measure.HERE=HERE
    measure.init()
    scores={}; summaries={}; sources={}
    for name in (ARM,*CONTROLS):
        folder=ROOT/'run/evaluation'/name/'aime24'
        receipt=read(folder/'1001.receipt.json')
        assert sha(folder/'1001.json')==receipt['sha256']
        archive=TRAJ/f'aime24_{name}.jsonl.gz'
        if not archive.exists():
            archive=HERE/archive.name
            if not archive.exists():measure.cell(('aime24',name))
        with gzip.open(archive,'rt') as f:rs=list(map(json.loads,f))
        assert len(rs)==360 and all(r['archive']==receipt['sha256'] for r in rs)
        order=[(r['hash'],r['j']) for r in rs]
        if name==ARM:ref=order
        assert order==ref and len(set(ref))==360
        scores[name]=np.asarray([r['official_budget'] for r in rs],dtype=float).reshape(30,12,-1).mean(1)*100
        assert abs(scores[name][:,-1].mean()-receipt['rate'])<.011
        summaries[name]=summarize.group(rs,'aime24');sources[name]=receipt
    ids=np.random.default_rng(20261124).integers(0,30,(10000,30))
    diff={}
    for m in CONTROLS:
        v=scores[ARM]-scores[m]
        diff[m]=dict(pp=v.mean(0).tolist(),interval95=np.percentile(v[ids].mean(1),[2.5,97.5],axis=0).T.tolist())
    return dict(receipts=sources,summary=summaries,paired=diff,budgets=measure.BUDGET['aime24'])


def main():
    monitors=monitoring()
    save(HERE/'training_metrics.json',monitors)
    with (OUT/'train.log').open('rb') as f,gzip.open(HERE/'train.log.gz','wb') as dest:shutil.copyfileobj(f,dest)
    from publish import milestone
    milestone(HERE,'Archive MassOnly training and first-batch health metrics',
              ['training_metrics.json','train.log.gz','first_batch.json'])
    windows=monitors['windows']
    collapsed=all(windows[k]['natural']<.15 for k in (75,100))
    evaluation=None if collapsed else endpoint()
    save(HERE/'final.json',dict(training=read(OUT/'trained.json'),monitoring=monitors,
                                evaluation=evaluation,collapsed=collapsed))
    lines=['# R-MassOnly@100','', '| Window end | Natural ends | Mean length | Full teacher KL |',
           '|---:|---:|---:|---:|']
    for k,w in windows.items():
        lines.append(f"| {k} | {w['natural']:.2%} | {w['mean_length']:.0f} | {w['all']['full_kl_mean']:.4f} |")
    files=['final.json','REPORT.md']
    if collapsed:
        lines.append('AIME24 skipped after two final windows below 15% natural termination.')
    else:
        summary=evaluation['summary'][ARM]
        lines.extend(['',f"AIME24 accuracy {summary['accuracy']:.2%}; tokens per correct {summary['tokens_per_correct']}.",''])
        for name,v in evaluation['paired'].items():
            lo,hi=v['interval95'][-1]
            lines.append(f"- Versus {name}: {v['pp'][-1]:+.2f} pp [{lo:+.2f}, {hi:+.2f}]")
        files.append('aime24_'+ARM+'.jsonl.gz')
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    milestone(HERE,'Report MassOnly endpoint and training health decision',files)


if __name__=='__main__':
    shutil.copyfile(OUT/'first-batch-reviewed.json',HERE/'first_batch.json')
    main()
