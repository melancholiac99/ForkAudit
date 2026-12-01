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
sys.path.insert(0,str(HERE.parent/'fc_opd_fkl'))
from publish import milestone
sys.path.pop(0)
sys.path.insert(0,str(HERE.parents[1]))
from launch import call, evaluate, read, save, sha, validate_checkpoint



BASELINE = HERE.parent/'ordinary_opd'


def link(alias, dest):
    dest.mkdir(parents=True,exist_ok=True)
    if not alias.exists():
        alias.symlink_to(dest,target_is_directory=True)
    assert alias.resolve()==dest.resolve()


def audit(ds, name):
    sys.path.insert(0,str(WORK.parent/'ordinary-opd/cpu-libs'))
    sys.path.insert(0,str(HERE.parent/'trajectory_audit/lambda_efficiency'))
    import measure, summarize
    measure.HERE=HERE
    measure.init()
    measure.cell((ds,name))
    def load(model):
        source=HERE if model.split("@")[0] in ARMS else BASELINE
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
    refs=['B','OPD-FKL@100','OPD-FKL@200','OPD-RKL32@200']
    arm,step=name.split('@')
    refs.extend(f'{other}@{step}' for other in ARMS[:ARMS.index(arm)])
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


def archive_training(ARM):
    out=WORK/ARM
    hp=HERE/"checkpoint_hashes.json"
    hashes=read(hp) if hp.exists() else {}
    for k in range(25,201,25):
        ck=out/f'checkpoint-{k}'
        validate_checkpoint(ck,k)
        assert len(list((ck/f'global_step{k}').glob('*optim_states.pt')))==4
        assert (ck/'scheduler.pt').is_file() and all((ck/f'rng_state_{i}.pth').is_file() for i in range(4))
        hashes[f'{ARM}@{k}']=sha(ck/'adapter_model.safetensors')
    save(HERE/'checkpoint_hashes.json',hashes)
    with (out/'train.log').open('rb') as src,gzip.open(HERE/f'{ARM}-train.log.gz','wb') as dst:
        shutil.copyfileobj(src,dst)
    shutil.copyfile(out/'windows.jsonl',HERE/f'{ARM}-windows.jsonl')
    milestone(HERE,f'Archive completed {ARM} training',['checkpoint_hashes.json',f'{ARM}-train.log.gz',f'{ARM}-windows.jsonl'])
    return hashes


def evaluate_all():
    hashes=read(HERE/'checkpoint_hashes.json')
    subprocess.run([sys.executable,str(HERE/'fixed.py')],check=True)
    milestone(HERE,'Measure three fork-branched arms on the fixed probe',['fixed_probe.json'])
    receipts={}
    lines=['# Fork-branched ordinary OPD','',
           'AIME24 thinking, 30 questions × 12 samples. Costs use four GPUs. Window times exclude setup and final checkpoint I/O.','',
           '|Arm|Step|Accuracy|Mean tokens|Tokens/correct|Training window seconds|Relative window cost|Extra teacher tokens / student tokens|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    baseline={}
    for arm in ARMS:
        for k in (100,200):
            name=f'{arm}@{k}'
            link(ROOT/'run/evaluation'/name,WORK/'evaluation'/name)
            receipt=evaluate(ROOT,os.environ.copy(),name,'aime24',1001)
            assert receipt['adapter_sha256']==hashes[name]
            receipts[name]=receipt
            save(HERE/'evaluation_receipts.json',receipts)
            milestone(HERE,f'Record {name} AIME24 receipt',['evaluation_receipts.json'])
            audit('aime24',name)
            summary=read(HERE/'summary.json')['aime24'][name]
            windows=[json.loads(line) for line in (HERE/f'{arm}-windows.jsonl').read_text().splitlines()]
            windows=[w for w in windows if w['step']%25==0 and w['step']<=k]
            assert [w['step'] for w in windows]==list(range(25,k+1,25))
            seconds=sum(w['seconds'] for w in windows)
            if arm==ARMS[0]: baseline[k]=seconds
            extra=sum(w['teacher_gen_tokens_per_resp']*w['responses'] for w in windows)
            tokens=sum(w['mean_length']*w['responses'] for w in windows)
            lines.append(f"|{arm}|{k}|{summary['accuracy']:.2%}|{summary['length']['mean']:.0f}|{summary['tokens_per_correct']:.0f}|{seconds:.0f}|{seconds/baseline[k]:.3f}|{extra/tokens:.2%}|")
    for name,refs in read(HERE/'paired.json')['aime24'].items():
        lines.extend(['',f'## {name}',''])
        for ref,result in refs.items():
            lo,hi=result['ci95']
            lines.append(f"- Difference from {ref} {result['pp']:+.2f} pp [{lo:+.2f}, {hi:+.2f}].")
    lines.extend(['','Budget curves recut the same archived outputs. Uncertainty reflects 30 paired questions and a single training seed.'])
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    milestone(HERE,'Report AIME24 gains and compute costs of fork recovery',['REPORT.md'])

if __name__=='__main__':
    if sys.argv[1]=='archive':
        archive_training(sys.argv[2])
    else:
        assert sys.argv[1:]==['evaluate']
        evaluate_all()
