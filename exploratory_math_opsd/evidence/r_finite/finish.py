"""Run the single registered endpoint and summarize the restored continuation."""
import gzip
import json
import os
import shutil
import sys
from pathlib import Path
import subprocess

import numpy as np
from train import HERE, ROOT, STORE, OUT
from launch import evaluate, read, save, sha

MODEL='R-Finite@200'
CONTROLS=['B','R@100','R-extension@200','R-switch@200','R-anchor@200']


def scores(model):
    folder=ROOT/'run/evaluation'/model/'aime24'
    receipt=read(folder/'1001.receipt.json')
    assert sha(folder/'1001.json')==receipt['sha256']
    rows=read(folder/'1001.json')['results']
    assert len(rows)==30 and all(len(q['generations'])==12 for q in rows)
    return {q['problem']:np.mean([g['correct'] for g in q['generations']])*100 for q in rows}


def steps():
    ranked=[]
    for rank in range(4):
        with (OUT/f'steps-{rank}.jsonl').open() as f:
            ranked.append({x['step']:x for x in map(json.loads,f)})
    result=[]
    for k in range(101,201):
        parts=[rank[k] for rank in ranked]
        row={key:sum(p[key] for p in parts) for key in ('positions','nonempty','tiny','repulsion','restore','original_l1','recovery_l1','binary_sum','weighted_binary_sum','official_sum')}
        values=np.concatenate([np.load(OUT/f'ratios-{k}-{r}.npy') for r in range(4)])
        row.update(step=k,seconds=max(p['seconds'] for p in parts),peak_bytes=max(p['peak_bytes'] for p in parts),
                   ratio_quantiles=np.percentile(values,[10,25,50,75,90]).tolist() if len(values) else [],
                   nonempty_fraction=row['nonempty']/row['positions'])
        for key in ('repulsion','restore'):
            for den in ('positions','nonempty'):
                row[key+'_per_'+den]=row[key]/row[den] if row[den] else None
        result.append(row)
    return result


def main():
    folder=STORE/'evaluation'
    folder.mkdir(exist_ok=True)
    alias=ROOT/'run/evaluation'/MODEL
    if not alias.exists():
        alias.symlink_to(folder,target_is_directory=True)
    assert alias.resolve()==folder
    receipt=evaluate(ROOT,dict(os.environ),MODEL,'aime24',1001)
    score=scores(MODEL)
    idx=np.random.default_rng(20261124).integers(0,30,(10000,30))
    contrasts={}
    for model in CONTROLS:
        baseline=scores(model)
        assert baseline.keys()==score.keys()
        diff=np.array([v-baseline[k] for k,v in score.items()])
        contrasts[model]=dict(difference_pp=diff.mean(),ci95=np.percentile(diff[idx].mean(1),[2.5,97.5]).tolist())
    sys.path.insert(0,'/mnt/data3/ForkAudit/ordinary-opd/cpu-libs')
    sys.path.insert(0,str(HERE.parent/'trajectory_audit/lambda_efficiency'))
    import measure
    import summarize
    measure.HERE=HERE
    measure.init()
    measure.cell(('aime24',MODEL))
    with gzip.open(HERE/f'aime24_{MODEL}.jsonl.gz','rt') as f:
        metrics=summarize.group(list(map(json.loads,f)),'aime24')
    training=steps()
    with (OUT/'train.log').open('rb') as source,gzip.open(HERE/'train.log.gz','wb') as dest:
        shutil.copyfileobj(source,dest)
    peak=contrasts['R@100']
    late=[contrasts[k] for k in ('R-extension@200','R-switch@200')]
    recovery=sum(r['recovery_l1'] for r in training)/sum(r['original_l1'] for r in training)
    lines=['# R-Finite@200','',f"AIME24 thinking: {np.mean(list(score.values())):.2f}% (30 questions × 12).",
           '', '| Control | Difference (pp) | Paired 95% interval |','|---|---:|---:|']
    for name,c in contrasts.items():
        lines.append(f"| {name} | {c['difference_pp']:+.2f} | [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}] |")
    lines+=['',f"Mean length {metrics['length']['mean']:.1f}, natural end {1-metrics['cap']:.1%}, tokens per correct answer {metrics['tokens_per_correct']:.1f}.",
            f"Recovery L1 divided by original group L1 over training: {recovery:.2%}.",
            'Point estimate above both step-200 continuation controls: '+str(all(x['difference_pp']>0 for x in late))+'.',
            'Paired interval supports exceeding R@100: '+str(peak['ci95'][0]>0)+'. Single training seed.']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    save(HERE/'final.json',dict(endpoint=receipt,contrasts=contrasts,steps=training,trajectory=metrics,budgets=measure.BUDGET['aime24'],
        inputs=read(OUT/'input-100.json'),resume=[read(OUT/f'resume-100-{r}.json') for r in range(4)],
        adapters={str(k):sha(OUT/f'checkpoint-{k}/adapter_model.safetensors') for k in (125,150,175,200)}))
    subprocess.run(['git','add','REPORT.md','final.json','train.log.gz',f'aime24_{MODEL}.jsonl.gz'],cwd=HERE,check=True)
    subprocess.run(['git','-c','user.name=ForkAudit','-c','user.email=forkaudit@localhost','commit','-m','Report finite restoration continuation and paired AIME24 endpoint'],cwd=HERE,check=True)
    subprocess.run([sys.executable,'/mnt/data3/ForkAudit/rfinite-publish.py','HEAD'],cwd=HERE,check=True)


if __name__=='__main__':
    main()
