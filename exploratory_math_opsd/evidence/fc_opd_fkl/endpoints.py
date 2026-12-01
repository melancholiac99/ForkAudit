"""Validate complete checkpoints, reuse official evaluators and audit paired trajectories."""
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np
from train import ARMS, HERE, ROOT, WORK
from publish import milestone
sys.path.insert(0,str(HERE.parents[1]))
from launch import call, evaluate, read, save, sha, validate_checkpoint
from math500_trajectory import DATA, DIGEST
import math500_long as long

ARM, = ARMS
BASELINE = HERE.parent/'ordinary_opd'


def link(alias, dest):
    dest.mkdir(parents=True,exist_ok=True)
    if not alias.exists():
        alias.symlink_to(dest,target_is_directory=True)
    assert alias.resolve()==dest.resolve()


def audit(ds, name, levels):
    sys.path.insert(0,str(WORK.parent/'ordinary-opd/cpu-libs'))
    sys.path.insert(0,str(HERE.parent/'trajectory_audit/lambda_efficiency'))
    import measure, summarize
    measure.HERE=HERE
    measure.init()
    measure.cell((ds,name))
    def load(model):
        source=HERE if model==name else BASELINE
        with gzip.open(source/f'{ds}_{model}.jsonl.gz','rt') as f:
            return [json.loads(line) for line in f]
    rows=load(name)
    size,samples=(30,12) if ds=='aime24' else (500,2)
    order=[(r['hash'],r['j']) for r in rows]
    assert len(set(order))==len(rows)==size*samples
    assert all(r['official_budget'][-1]==r['correct'] for r in rows)
    summary=summarize.group(rows,ds)
    summary['budget_tokens']=measure.BUDGET[ds]
    seg=summary['segments'][0]
    summary['repeated_equation_rate']=seg['rep_equation']/seg['equation'] if seg['equation'] else None
    if ds=='nonthinking':
        summary['levels']={i:summarize.group([r for r in rows if levels[r['hash']]==i],ds) for i in range(1,6)}
    refs=['B','OPD-FKL@100','OPD-FKL@200']
    if ds=='aime24': refs.append('OPD-RKL32@200')
    idx=np.random.default_rng(20261124).integers(size,size=(10000,size))
    paired={}
    for ref in refs:
        others=load(ref)
        assert order==[(r['hash'],r['j']) for r in others]
        delta=np.array([int(a['correct'])-int(b['correct']) for a,b in zip(rows,others)]).reshape(size,samples).mean(1)*100
        paired[ref]=dict(pp=delta.mean(),ci95=np.percentile(delta[idx].mean(1),[2.5,97.5]).tolist())
    for file, data in [('summary.json',summary),('paired.json',paired)]:
        path=HERE/file
        existing=read(path) if path.exists() else {}
        existing.setdefault(ds,{})[name]=data
        save(path,existing)
    milestone(HERE,f'Audit {name} on {ds}',[f'{ds}_{name}.jsonl.gz','paired.json','summary.json'])


def archive_training():
    out=WORK/ARM
    hashes={}
    for k in range(25,201,25):
        ck=out/f'checkpoint-{k}'
        validate_checkpoint(ck,k)
        assert len(list((ck/f'global_step{k}').glob('*optim_states.pt')))==4
        assert (ck/'scheduler.pt').is_file() and all((ck/f'rng_state_{i}.pth').is_file() for i in range(4))
        hashes[f'{ARM}@{k}']=sha(ck/'adapter_model.safetensors')
    save(HERE/'checkpoint_hashes.json',hashes)
    with (out/'train.log').open('rb') as src,gzip.open(HERE/'train.log.gz','wb') as dst:
        shutil.copyfileobj(src,dst)
    milestone(HERE,'Archive completed FC-OPD-FKL training',['checkpoint_hashes.json','train.log.gz'])
    return hashes


def main():
    hashes=archive_training()
    subprocess.run([sys.executable,str(HERE/'fixed.py')],check=True)
    milestone(HERE,'Measure FC checkpoints on the original fixed prefixes',['fixed_probe.json'])
    assert sha(DATA/'test.jsonl')==DIGEST
    rows=[json.loads(s) for s in (DATA/'test.jsonl').read_text().splitlines()]
    levels={hashlib.sha256(r['problem'].encode()).hexdigest():int(r['level']) for r in rows}
    assert len(levels)==500 and set(levels.values())==set(range(1,6))
    receipts={}
    for k in (100,200):
        name=f'{ARM}@{k}'
        link(ROOT/'run/evaluation'/name,WORK/'evaluation'/name)
        link(long.OUT/('nonthinking-'+name),WORK/'math500'/name)
        for ds in ('aime24','nonthinking'):
            if ds=='aime24':
                rec=evaluate(ROOT,os.environ.copy(),name,ds,1001)
                assert rec['adapter_sha256']==hashes[name]
            else:
                _,rec=long.evaluate_cell(False,name,16384,rows,hashes,call)
            receipts.setdefault(name,{})[ds]=rec
            save(HERE/'evaluation_receipts.json',receipts)
            milestone(HERE,f'Record {name} {ds} evaluation receipt',['evaluation_receipts.json'])
            audit(ds,name,levels)
    stats=read(HERE/'summary.json')
    pairs=read(HERE/'paired.json')
    lines=['# FC-OPD-FKL','', 'Single training seed 42. Intervals resample paired questions.', '']
    for ds,cells in stats.items():
        lines += [f'## {ds}', '']
        for name,s in cells.items():
            lines += [f"**{name}** accuracy {s['accuracy']:.2%}, mean length {s['length']['mean']:.0f}, tokens/correct {s['tokens_per_correct']:.0f}, cap {s['cap']:.2%}, missing {s['missing']:.2%}, repeated equations {s['repeated_equation_rate']:.2%}, closing think tag {s['end_think']:.2%}.",'']
            lines += [f"- {b} tokens — {v:.2%}" for b,v in zip(s['budget_tokens'],s['budget'])]
            lines += ['',*[f"- Minus {ref}, {v['pp']:+.2f} pp [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]" for ref,v in pairs[ds][name].items()],'']
            if 'levels' in s:
                lines += [f"- Level {i} — {v['accuracy']:.2%} ({v['n']} answers)" for i,v in s['levels'].items()]+['']
    lines+=['## Fixed probe','','| State | Teacher FKL | Entropy | Top-1 |','|---|---:|---:|---:|']
    for name,v in read(HERE/'fixed_probe.json').items():
        lines.append(f"| {name} | {v['teacher_forward_kl']:.5f} | {v['entropy']:.5f} | {v['top1']:.2%} |")
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    milestone(HERE,'Report FC-OPD-FKL endpoints and paired comparisons',['REPORT.md'])


if __name__=='__main__':
    if (HERE/'CANCEL_EVAL.md').exists():
        archive_training()
    else:
        main()
