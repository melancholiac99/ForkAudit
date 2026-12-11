"""Finish the matched length pilot, retaining sharded evaluations and paired results."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from train import BASE, EVAL, HERE, PYTHON, ROOT, train

sys.path.insert(0, str(HERE.parents[1]))
import run_sequence as hist


def run(cmd, dest, gpu):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,HF_HUB_OFFLINE='1',WANDB_MODE='disabled',OPENBLAS_NUM_THREADS='1')
    with dest.open('a') as log:
        subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)


def export(folder):
    out=folder/'export'
    model=out/'model.safetensors'
    if (out/'verified.json').exists():
        assert json.loads((out/'verified.json').read_text()) == {'model.safetensors':hist.sha(model)}
        return
    subprocess.run([PYTHON,'-m','verl.model_merger','merge','--backend','fsdp','--local_dir',
                    str(folder/'checkpoints/global_step_10/actor'),'--target_dir',str(out)],
                   env=dict(os.environ,PYTHONPATH=str(folder/'backend'),HF_HUB_OFFLINE='1'),check=True)
    (out/'verified.json').write_text(json.dumps({'model.safetensors':hist.sha(model)}))


def score_lane(folder, arm, year, lane):
    sys.path.insert(0,str(HERE.parents[2]/'exploratory_selfrl_opd'))
    import benchmark
    benchmark.ROOT=folder/arm
    benchmark.model_path=lambda _:folder/arm/'export'
    benchmark.shard(arm,year,lane,compression_level=1)


def finish():
    while subprocess.run(['systemctl','--user','is-active','--quiet','opd-long-response-8192']).returncode == 0:
        time.sleep(15)
    cap=8192
    if not (ROOT/str(cap)/'graft/completed.json').exists():
        failed=next(a for a in ('adam','graft') if not (ROOT/str(cap)/a/'completed.json').exists())
        text=(ROOT/str(cap)/failed/'launch.log').read_text(errors='replace')
        if not any(k in text.lower() for k in ('cuda out of memory','torch.outofmemoryerror','no available memory for the cache blocks')):
            raise RuntimeError(f'Inspect 8192 {failed} failure before changing length')
        cap=4096
        for arm in ('adam','graft'):
            train(cap,arm)
    folder=ROOT/str(cap)
    if not (folder/'panel.json').exists():
        run([EVAL,str(HERE/'holdout.py'),'panel',str(cap)],folder/'panel.log','0')
    for arm in ('adam','graft'):
        export(folder/arm)
        link=folder/arm/'student'
        if not link.exists():
            link.symlink_to(BASE/'student')
    if not (folder/'holdout.json').exists():
        run([PYTHON,str(HERE/'holdout.py'),'score',str(cap)],folder/'holdout.log','0')
    years=('aime24','aime25')
    def worker(gpu):
        for arm in ('adam','graft'):
            for year in years:
                for lane in (gpu+2,gpu):
                    dest=folder/arm
                    if not hist.verified(dest,arm,year,lane):
                        run([EVAL,__file__,str(cap),arm,year,str(lane)],dest/f'{year}-{lane}.log',str(gpu))
                    assert hist.verified(dest,arm,year,lane)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(worker,(0,1)))
    out={}
    for year in years:
        out[year]={}
        for arm in ('adam','graft'):
            scores={}
            for lane in range(4):
                p=folder/arm/'evaluation'/arm/year/f'{lane}.jsonl.gz'
                assert json.loads(p.with_suffix('.receipt.json').read_text())['weight_files']==json.loads((folder/arm/'export/verified.json').read_text())
                with gzip.open(p,'rt') as f:
                    for r in map(json.loads,f):
                        k=r['question'],r['sample']
                        assert k not in scores and k[0]%4==lane and r['seed']==1001+k[0]
                        scores[k]=int(r['correct'])
            assert set(scores)=={(q,j) for q in range(30) for j in range(12)}
            out[year][arm]=[sum(scores[q,j] for j in range(12)) for q in range(30)]
    (folder/'aime.json').write_text(json.dumps(out,indent=2))
    (ROOT/'complete.json').write_text(json.dumps(dict(cap=cap,steps=10)))


if __name__=='__main__':
    if len(sys.argv)>1:
        score_lane(ROOT/sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]))
    else:
        finish()
