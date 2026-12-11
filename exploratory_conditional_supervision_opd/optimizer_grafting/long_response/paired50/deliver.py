"""Build and publish a scoped single-commit archive after all three jobs finish."""
import csv
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
ROOT = Path('/mnt/data5/ForkAudit/long-response')
BATCH = HERE.parent/'batch_scale'
DYN = HERE/'dynamics'
BASELINE = '050e0de2240b619d0afe6cce70234c539c0d284b'
def read(p):
    return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
def git(*args,env=None):
    return subprocess.check_output(['git','-c','user.name=ForkAudit Experiments','-c','user.email=forkaudit@users.noreply.github.com',*map(str,args)],cwd=REPO,env=env,text=True).strip()
def main(training_only=False):
    raw=ROOT/'batch-scale-v1'
    if not training_only:
        while not ((BATCH/'batch_curve.json').is_file() and (ROOT/'rank-publication.json').is_file() and (ROOT/'paired50-status').read_text()=='complete' and (DYN/'checkpoint_summary.json').is_file() and (raw/'results.json').is_file() and (raw/'rank_transfer.json').is_file()):
            time.sleep(60)
        x=read(raw/'results.json')
        lengths=np.array(x['held_lengths'])
        assert len(set(x['qids']))==32 and len(lengths)==32 and (lengths>0).all()
        scores={k:np.array(v) for k,v in x['rows'].items()}
        d={k:scores[k+'_graft']-scores[k+'_adam'] for k in 'ABC'}
        h=(d['A']+d['B'])/2
        draws=np.random.default_rng(7128).integers(32,size=(10000,32))
        for key,vec in [('batch64',h),('batch128',d['C']),('interaction',d['C']-h)]:
            np.testing.assert_allclose([vec.sum()/lengths.sum(),*np.percentile(vec[draws].sum(1)/lengths[draws].sum(1),[2.5,97.5])],x[key])
        for name in ['results.json','A_blocks.json','B_blocks.json','C_blocks.json']:
            shutil.copyfile(raw/name,BATCH/name)
        input_hashes={p.name:sha(p) for p in (raw/'split.json',raw/'train.json',ROOT/'8192/panel.json')}
        (BATCH/'input_hashes.json').write_text(json.dumps(input_hashes,indent=2))
        rank=read(raw/'rank_transfer.json')
        assert rank['qids']==x['qids'] and rank['held_lengths']==x['held_lengths']
        for fold in ('A','B'):
            for arm in ('adam','graft'):
                np.testing.assert_array_equal(rank['rows'][fold+'_'+arm],x['rows'][fold+'_'+arm])
        rr=rank['rows']
        diff=np.mean([np.subtract(rr[f+'_borrow'],rr[f+'_random']) for f in 'AB'],axis=0)
        np.testing.assert_allclose(rank['contrasts']['mean']['borrow_minus_random'],
            [diff.sum()/lengths.sum(),*np.percentile(diff[draws].sum(1)/lengths[draws].sum(1),[2.5,97.5])])
        shutil.copyfile(raw/'rank_transfer.json',BATCH/'rank_transfer.json')
    online=list(csv.DictReader((DYN/'online.csv').open()))
    fixed=read(DYN/'checkpoint_summary.json')
    assert len(fixed)==4 and all(np.isfinite(i['gain']) for i in fixed)
    lines=['# Long-response OPD: 50-step comparison','',
           'AdamW trained on two GPUs; Grafting on four. One run per arm. GPU-hours count logged optimizer steps only.','',
           '| Arm | Step | AIME24 | AIME25 | Macro | Online loss | Entropy | Preclip norm | Step GPU-hours |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    receipts={}; counts={}
    for arm,label in [('adam25','AdamW'),('graft50','Grafting')]:
        rs=[v for v in online if v['arm']==label]
        assert [int(v['step']) for v in rs]==list(range(1,51))
        folder=ROOT/arm
        shutil.copyfile(folder/'argv50.json',HERE/f'{arm}-argv.json')
        for step in (25,50):
            pct=[]
            weights=read(folder/'export'/str(step)/'verified.json')
            for year in ('aime24','aime25'):
                group=f'{arm}/{step}/{year}'
                answers={}; receipts[group]=[]
                for lane in range(4):
                    p=folder/'evaluation'/str(step)/year/f'{lane}.jsonl.gz'
                    rec=read(p.with_suffix('.receipt.json'))
                    assert rec['sha256']==sha(p) and rec['weight_files']==weights
                    receipts[group].append(rec)
                    with gzip.open(p,'rt') as f:
                        for row in map(json.loads,f):
                            key=row['question'],row['sample']
                            assert key not in answers and key[0]%4==lane and row['budget_accuracy']['38912']==row['correct']
                            answers[key]=int(row['correct'])
                assert set(answers)=={(q,s) for q in range(30) for s in range(12)}
                counts[group]=[sum(answers[q,s] for s in range(12)) for q in range(30)]
                pct.append(100*sum(counts[group])/360)
            v=rs[step-1]
            lines.append(f"| {label} | {step} | {pct[0]:.2f}% | {pct[1]:.2f}% | {np.mean(pct):.2f}% | "+' | '.join(f'{float(v[k]):.4f}' for k in ['online_loss','entropy','grad_norm','step_gpu_hours_cumulative'])+' |')
    (HERE/'receipts.json').write_text(json.dumps(receipts,indent=2))
    (HERE/'per_question.json').write_text(json.dumps(counts,indent=2))
    intervals={}
    for step in (25,50):
        rng=np.random.default_rng(20261211)
        dd=[]; draws=[]
        for y in ('aime24','aime25'):
            diff=(np.array(counts[f'graft50/{step}/{y}'])-counts[f'adam25/{step}/{y}'])*100/12
            dd.append(diff.mean())
            draws.append(diff[rng.integers(30,size=(10000,30))].mean(axis=1))
        intervals[step]=[float(np.mean(dd)),*np.percentile(np.mean(draws,axis=0),[2.5,97.5])]
    lines+=['', 'Grafting minus AdamW, AIME Macro percentage points (paired by question, resampled within year; not a training-seed interval):',
            *[f'- Step {k}: {v[0]:+.2f} pp, 95% interval [{v[1]:+.2f}, {v[2]:+.2f}].' for k,v in intervals.items()]]
    lines+=['','## Learning dynamics','',
            'Full-vocabulary entropy and KL below use the same 32 Base prefixes. Gain is the token-weighted improvement on the frozen clipped Top16 surrogate.','',
            '| Arm | Step | Entropy | KL to Base | Frozen gain | Interval gain / path length |',
            '|---|---:|---:|---:|---:|---:|']
    for v in fixed:
        lines.append(f"| {v['arm']} | {v['step']} | {v['entropy']:.5f} | {v['kl_to_base']:.5f} | {v['gain']:.6f} | {v['interval_gain_per_path']:.6f} |")
    lines+=['','[Online curves](dynamics/online.png) · [Per-step data](dynamics/online.csv) · [Compute and inference budgets](dynamics/efficiency.png) · [Metric definitions](dynamics/README.md).',
            '', 'The 50-step AIME difference is a single-run point estimate. The online trajectories and GPU counts differ; fixed-prefix measurements control the evaluation prefixes, not training randomness.']
    if not training_only:
        lo,hi=x['interaction'][1:]
        verdict=('Grafting advantage shrank' if hi<0 else 'Grafting advantage grew' if lo>0 else 'Change in advantage was not resolved')
        lines+=['','## Frozen batch-size replay','',f"Batch64 Graft minus Adam: {x['batch64']}; batch128: {x['batch128']}.",
                f"Interaction (128 minus 64): {x['interaction']}. {verdict} on this Base draw; CIs resample held-out questions only.",'',
                'See [online dynamics](dynamics/online.png), [compute and checkpoint efficiency](dynamics/efficiency.png) and [checkpoint measurements](dynamics/checkpoint_summary.json).']
        curve=read(BATCH/'batch_curve.json')
        np.testing.assert_allclose(curve['128-64'],x['interaction'])
        lines+=['','## Matched 32 / 64 / 128 trajectories','',
                '| Source size | AdamW gain | Grafting gain | Gap |','|---|---:|---:|---:|']
        for size in ('32','64','128'):
            v=curve[size]
            lines.append(f"| {size} | {v['adam'][0]:.6f} | {v['graft'][0]:.6f} | {v['gap'][0]:.6f} |")
        lines+=['',f"Change in gap, 64 minus 32: {curve['64-32']}; 128 minus 64: {curve['128-64']}.",
                'Nested-split diagnostic; question bootstrap is conditional on this single trajectory bank.']
        rank_summary=rank['contrasts']['mean']
        lines+=['','## Cross-batch magnitude ranking','',
                f"Borrowed minus random (estimate and paired 95% interval): {rank_summary['borrow_minus_random']}.",
                f"Borrowed minus original: {rank_summary['borrow_minus_original']}. Recovery: {rank_summary['recovery']}.",
                'Both swaps use the same held-out panel; inference is conditional on the split and random control.']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    files=[REPO/'exploratory_selfrl_opd/benchmark.py']
    for directory in [HERE.parent/'adam25',HERE,DYN]+([] if training_only else [BATCH]):
        files += [p for p in directory.iterdir() if p.is_file() and p.suffix in {'.py','.sh','.md','.json','.png','.csv'}]
    paths=[str(p.relative_to(REPO)) for p in files]
    with tempfile.TemporaryDirectory() as temp:
        env=dict(os.environ,GIT_INDEX_FILE=temp+'/index')
        git('fetch','origin','refs/heads/credit-grok')
        parent=git('rev-parse','FETCH_HEAD')
        previous=ROOT/('training-publication.json' if training_only else 'rank-publication.json')
        baseline=read(previous)['commit'] if previous.exists() else BASELINE
        assert not git('diff','--name-only',baseline,parent,'--',*paths),'Remote changed overlapping files; review first'
        git('read-tree',parent,env=env)
        git('add','-f','--',*paths,env=env)
        tree=git('write-tree',env=env)
        commit=git('commit-tree',tree,'-p',parent,'-m',('Archive long-response AIME and optimization dynamics' if training_only else 'Add cross-batch magnitude ranking and batch-size replay'))
        git('push','origin',commit+':refs/heads/credit-grok')
        assert git('ls-remote','origin','refs/heads/credit-grok').split()[0]==commit
        (ROOT/('training-publication.json' if training_only else 'combined-publication.json')).write_text(json.dumps(dict(commit=commit,report=str((HERE/'REPORT.md').relative_to(REPO)))))
if __name__=='__main__':
    import sys
    main('--training' in sys.argv)
