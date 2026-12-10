"""Run the four historical logical shards per task on two physical GPUs."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/data5/ForkAudit/gen2-training')
sys.path.insert(0,str(HERE.parents[1]))
import run_sequence as hist


def shard(arm, task, lane):
    sys.path.insert(0,str(HERE.parents[2]/'exploratory_selfrl_opd'))
    import benchmark
    benchmark.ROOT=ROOT/arm
    benchmark.model_path=lambda _: ROOT/arm/'export'
    benchmark.shard(arm,task,lane,compression_level=1)


def evaluate(arm):
    run=ROOT/arm
    assert (run/'completed.json').exists()
    export=run/'export'
    if not (export/'verified.json').exists():
        subprocess.run([sys.executable,'-m','verl.model_merger','merge','--backend','fsdp',
                        '--local_dir',str(run/'checkpoints/global_step_50/actor'),'--target_dir',str(export)],
                       env=dict(os.environ,PYTHONPATH=str(run/'backend'),HF_HUB_OFFLINE='1'),check=True)
        hashes={p.name:hist.sha(p) for p in export.glob('*.safetensors')}
        assert hashes
        (export/'verified.json').write_text(json.dumps(hashes))
    if not (run/'student').exists(): (run/'student').symlink_to(hist.BASE/'student')
    def worker(gpu):
        for task in hist.TASKS:
            for lane in (gpu,gpu+2):
                for attempt in range(3):
                    if hist.verified(run,arm,task,lane):break
                    with (run/f'eval-{task}-{lane}.log').open('a') as log:
                        subprocess.run([hist.EP,__file__,arm,task,str(lane)],
                            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',TMPDIR=str(run/'tmp'),
                                     XDG_CACHE_HOME=str(run/'cache'),OPENBLAS_NUM_THREADS='1'),
                            stdout=log,stderr=subprocess.STDOUT)
                assert hist.verified(run,arm,task,lane)
    with ThreadPoolExecutor(2) as pool:list(pool.map(worker,[0,1]))


def report():
    import numpy as np
    raw={}
    for task in hist.TASKS:
        raw[task]={}
        for arm in ('fixed','budget'):
            scores={}
            for lane in range(4):
                assert hist.verified(ROOT/arm,arm,task,lane)
                with gzip.open(ROOT/arm/'evaluation'/arm/task/f'{lane}.jsonl.gz','rt') as f:
                    for line in f:
                        row=json.loads(line)
                        key=(row['question'],row['sample'])
                        assert key not in scores and key[0]%4==lane
                        scores[key]=bool(row['correct'])
            n,k=(500,2) if task=='math500' else (30,12)
            raw[task][arm]=[sum(scores[q,j] for j in range(k))/k for q in range(n)]
    rng=np.random.default_rng(42)
    results={}
    draws={}
    for task,arms in raw.items():
        d=np.subtract(arms['budget'],arms['fixed'])
        draws[task]=d[rng.integers(len(d),size=(10000,len(d)))].mean(axis=1)
        results[task]={a:np.mean(v) for a,v in arms.items()}
        results[task]['paired_delta_pp']=[100*d.mean(),*np.quantile(100*draws[task],[.025,.975])]
    macro=(draws['aime24']+draws['aime25'])/2
    results['aime_macro']={a:(results['aime24'][a]+results['aime25'][a])/2 for a in ('budget','fixed')}
    results['aime_macro']['paired_delta_pp']=[(results['aime24']['paired_delta_pp'][0]+results['aime25']['paired_delta_pp'][0])/2,
                                            *np.quantile(100*macro,[.025,.975])]
    for filename,data in [('per_question.json',raw),('results.json',results)]:
        (HERE/filename).write_text(json.dumps(data,indent=2)+'\n')

if __name__=='__main__':
    if len(sys.argv)>1:shard(sys.argv[1],sys.argv[2],int(sys.argv[3]))
    else:
        for arm in ('budget','fixed'):evaluate(arm)
        report()
