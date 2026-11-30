"""Evaluate validated checkpoints, then audit the stored outputs on CPU."""
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from train import ARMS,HERE,ROOT,WORK
sys.path.insert(0,str(HERE.parents[1]))
from launch import evaluate,call,validate_checkpoint,sha,read,save
import math500_long as long
from math500_trajectory import DATA,DIGEST

STATES=[f'{a}@{k}' for a in ARMS for k in (100,200)]


def link_out(alias,dest):
    dest.mkdir(parents=True,exist_ok=True)
    if not alias.exists():alias.symlink_to(dest,target_is_directory=True)
    assert alias.resolve()==dest.resolve()


def evaluate_all():
    rowsfile=DATA/'test.jsonl'
    assert sha(rowsfile)==DIGEST
    rows=[json.loads(s) for s in rowsfile.read_text().splitlines()]
    assert len(rows)==500
    hashes={}
    receipts={}
    for arm in ARMS:
        folder=WORK/arm
        for k in range(25,201,25):
            path=folder/f'checkpoint-{k}'
            validate_checkpoint(path,k)
            assert len(list((path/f'global_step{k}').glob('*optim_states.pt')))==4
            assert all((path/f'rng_state_{i}.pth').is_file() for i in range(4)) and (path/'scheduler.pt').is_file()
            hashes[f'{arm}@{k}']=sha(path/'adapter_model.safetensors')
        shutil.copyfile(folder/'windows.jsonl',HERE/f'{arm}-windows.jsonl')
        with (folder/'train.log').open('rb') as src,gzip.open(HERE/f'{arm}-train.log.gz','wb') as dst:
            shutil.copyfileobj(src,dst)
    save(HERE/'checkpoint_hashes.json',hashes)
    for name in STATES:
        link_out(ROOT/'run/evaluation'/name,WORK/'evaluation'/name)
        link_out(long.OUT/('nonthinking-'+name),WORK/'math500'/name)
        receipts[name]=dict(aime24=evaluate(ROOT,os.environ.copy(),name,'aime24',1001))
        assert receipts[name]['aime24']['adapter_sha256']==hashes[name]
        _,receipts[name]['nonthinking']=long.evaluate_cell(False,name,16384,rows,hashes,call)
        save(HERE/'evaluation_receipts.json',receipts)


def audits():
    # Isolated CPU dependency used by the archived suffix-array audit.
    sys.path.insert(0,str(WORK/'cpu-libs'))
    path=HERE.parent/'trajectory_audit/lambda_efficiency'
    sys.path.insert(0,str(path))
    import measure, summarize
    measure.HERE=HERE
    measure.init()
    for ds in measure.BUDGET:
        for name in ['B','R@100']:
            shutil.copyfile(path/f'{ds}_{name}.jsonl.gz',HERE/f'{ds}_{name}.jsonl.gz')
        for name in STATES:
            dest=HERE/f'{ds}_{name}.jsonl.gz'
            if not dest.exists():measure.cell((ds,name))
    summarize.HERE=HERE
    summarize.ARMS=['B','R@100',*STATES]
    summarize.results()
    # R@200 has an archived AIME24 cell only. Do not regenerate a historical reference.
    measure.cell(('aime24','R-extension@200'))
    import numpy as np
    ds='aime24'
    r=summarize.load(ds,'R-extension@200')
    out={'summary':summarize.group(r,ds),'paired_pp':{}}
    rng=np.random.default_rng(20261124)
    idx=rng.integers(0,30,(10000,30))
    for name in STATES:
        cur=summarize.load(ds,name)
        assert [(a['hash'],a['j']) for a in cur]==[(a['hash'],a['j']) for a in r]
        dif=np.array([int(a['correct'])-int(b['correct']) for a,b in zip(cur,r)]).reshape(30,12).mean(1)*100
        out['paired_pp'][name]=[dif.mean(),*np.quantile(dif[idx].mean(1),[.025,.975])]
    save(HERE/'r200_historical.json',out)


def report():
    stats=read(HERE/'summary.json')
    pairs=read(HERE/'paired.json')
    fixed=read(HERE/'fixed_probe.json')
    lines=['# Ordinary OPD, single seed','',
           '| State | AIME24 accuracy | MATH-500 accuracy | AIME tokens | MATH tokens | Fixed KL(q‖p) | Teacher agreement |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in ('B','R@100',*STATES):
        a,b=[stats[d][name] for d in ('aime24','nonthinking')]
        f=fixed.get(name)
        probe=f"{f['teacher_forward_kl']:.4f} | {f['top1']:.1%}" if f else '— | —'
        lines.append(f"| {name} | {a['accuracy']:.2%} | {b['accuracy']:.2%} | {a['length']['mean']:.0f} | {b['length']['mean']:.0f} | {probe} |")
    for ds in stats:
        lines+=['',f'## {ds}','']
        for arm in ARMS:
            n100,n200=[f'{arm}@{k}' for k in (100,200)]
            def contrast(x,y):
                return pairs[ds]['all']['contrasts'][y+' minus '+x]['accuracy']
            for x,y in [('B',n100),('B',n200),(n100,n200)]:
                v,lo,hi=contrast(x,y)
                lines.append(f'- {y} minus {x}: {v*100:+.2f} pp [{lo*100:+.2f}, {hi*100:+.2f}].')
            a,b=[stats[ds][n] for n in (n100,n200)]
            band_diffs={k:b['bands'][k]['accuracy']-a['bands'][k]['accuracy'] for k in ('hard','mid','easy') if a['bands'][k]['n']}
            lines.extend(['',f"{arm}, @100 → @200: tokens per correct {a['tokens_per_correct']:.0f} → {b['tokens_per_correct']:.0f}; "
                          f"cap {a['cap']:.1%} → {b['cap']:.1%}; missing {a['missing']:.1%} → {b['missing']:.1%}. "
                          f"Explicit wrong→right events {a['explicit']['wr']} → {b['explicit']['wr']}, right→wrong {a['explicit']['rw']} → {b['explicit']['rw']}. "
                          f"Difficulty-band accuracy changes in pp: "+', '.join(f'{k} {v*100:+.1f}' for k,v in band_diffs.items())+'.',''])
        v,lo,hi=pairs[ds]['all']['contrasts']['OPD-RKL32@200 minus OPD-FKL@200']['accuracy']
        lines.append(f'RKL32 minus FKL at @200: {v*100:+.2f} pp [{lo*100:+.2f}, {hi*100:+.2f}].')
    lines+=['','## Interpretation','']
    for arm in ARMS:
        early,late=[f'{arm}@{step}' for step in (100,200)]
        fd=fixed[late]['teacher_forward_kl']-fixed[early]['teacher_forward_kl']
        for ds in stats:
            pairs_ds=pairs[ds]['all']['contrasts']
            first=pairs_ds[early+' minus B']['accuracy']
            end=pairs_ds[late+' minus B']['accuracy']
            change=pairs_ds[late+' minus '+early]['accuracy']
            if end[1]>0 and first[1]>0:
                sustained='both checkpoints exceed B on the paired interval'
            elif end[1]>0:
                sustained='only the endpoint establishes a gain over B'
            else:
                sustained='a sustained gain over B is unresolved'
            if first[1]>0 and change[2]<0:
                shape='an early rise followed by a decline is detected'
            elif first[0]>0 and change[0]<0:
                shape='the point estimates rise then fall, with uncertainty in this pattern'
            else:
                shape='the estimates do not show an early rise followed by a fall'
            fit='closer teacher fit accompanies a lower accuracy estimate' if fd<0 and change[0]<0 else 'fit and accuracy require separate readings'
            lines.append(f'- {arm}, {ds}: {sustained}; {shape}. Fixed-probe forward KL changes by {fd:+.4f} and accuracy changes by {100*change[0]:+.2f} pp; {fit}.')
    for ds in stats:
        names=[f'{arm}@200' for arm in ARMS]
        for name in names:
            z=stats[ds][name]
            r=z['explicit']
            denom=sum(z['segments'][0].get(k,0) for k in ['equation'])
            lines.append(f"- {name}, {ds}: {z['cap_tokens']:.1%} of the token budget is spent on capped trajectories; "
                         f"{r['post']:,} text tokens follow the first observable correct candidate, "
                         f"{r['no_hit']:,} belong to answers with no such candidate. Repeated equations comprise "
                         f"{z['segments'][0]['rep_equation']/max(denom,1):.1%} of detected equations.")
    missed={ds:sum(stats[ds][f'{arm}@200']['cap_and_missing'] for arm in ARMS)/len(ARMS) for ds in stats}
    most=max(missed,key=missed.get)
    lines+=['',f"Operational issue to investigate: the larger endpoint share of jointly capped and missing responses is {missed[most]:.1%} on {most} (equal weight across arms). "
            "The question-level difficulty bands, answer timings and repetition counts in summary.json distinguish candidate explanations; these observations alone do not identify a causal training intervention."]
    lines+=['','Teacher fit is measured on the same 76,525 B-prefix positions. Accuracy intervals resample questions and do not capture training-seed variation. RKL32 differs from FKL in both KL direction and support; causal attribution to direction alone is unavailable. Budget curves recut existing answers. Repetition counts locate repeated text or equations; they do not establish that the reasoning is unproductive.']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    subprocess.run([sys.executable,str(HERE/'fixed.py')],check=True)
    evaluate_all()
    audits()
    report()
