"""Reuse the registered long evaluator for B0 and short-prefix @50."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=Path('/run/selfrl').resolve()
ROOT=BASE.parent/'short-prefix-opd'
sys.path.insert(0,str(HERE.parent/'exploratory_selfrl_opd'))
from benchmark import TASKS

def lane_run(state,task,lane):
    import benchmark
    benchmark.ROOT=ROOT
    benchmark.model_path=lambda _: BASE/'student' if state=='B0' else ROOT/'export50'
    benchmark.shard(state,task,lane)

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def summary():
    from benchmark import questions
    rng=np.random.default_rng(20261124)
    report={};task_draws=[]
    for task in TASKS:
        n=len(questions(task));k=2 if task=='math500' else 12
        by_state={};stats={}
        for state in ('B0','short50'):
            data=[]
            for lane in range(4):
                f=ROOT/'evaluation'/state/task/f'{lane}.jsonl.gz'
                assert digest(f)==json.loads(f.with_suffix('.receipt.json').read_text())['sha256']
                with gzip.open(f,'rt') as g:data.extend(json.loads(l) for l in g)
            data.sort(key=lambda r:(r['question'],r['sample']))
            assert [(r['question'],r['sample']) for r in data]==[(i,j) for i in range(n) for j in range(k)]
            correct=np.array([r['correct'] for r in data],dtype=float).reshape(n,k).mean(1)
            by_state[state]=correct
            stats[state]=dict(accuracy=correct.mean(),mean_tokens=np.mean([r['length'] for r in data]),
                capped=np.mean([r['finish']=='length' for r in data]),missing=np.mean([not r['answer'] for r in data]),
                natural=np.mean([r['finish']=='stop' for r in data]),budgets={b:np.mean([r['budget_accuracy'][b] for r in data]) for b in data[0]['budget_accuracy']})
        delta=by_state['short50']-by_state['B0'];draw=delta[rng.integers(0,n,(10000,n))].mean(1)
        report[task]=dict(states=stats,diff_pp=100*delta.mean(),ci_pp=np.percentile(100*draw,[2.5,97.5]).tolist())
        if task!='math500':task_draws.append(draw)
    macro=100*np.mean(task_draws,axis=0)
    report['competition_macro']=dict(diff_pp=np.mean([report[t]['diff_pp'] for t in TASKS[:3]]),ci_pp=np.percentile(macro,[2.5,97.5]).tolist(),positive_signal=bool(np.percentile(macro,2.5)>0))
    (ROOT/'final.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

def run():
    while subprocess.run(['systemctl','is-active','--quiet','short-prefix-opd']).returncode==0:time.sleep(15)
    if not (ROOT/'baseline-2048/receipt.json').exists():raise RuntimeError('Training receipt missing. Inspect training service.')
    link=ROOT/'student'
    if not link.exists():link.symlink_to(BASE/'student',target_is_directory=True)
    assert link.resolve()==BASE/'student'
    actor=ROOT/'baseline-2048/checkpoints/global_step_50/actor'
    dst=ROOT/'export50'
    py='/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python'
    env=dict(os.environ,PYTHONPATH=str(ROOT/'baseline-2048/backend'),HF_HUB_OFFLINE='1',TMPDIR=str(BASE/'tmp'),XDG_CACHE_HOME=str(BASE/'cache'))
    if not (ROOT/'merge_receipt.json').exists():
        subprocess.run([py,'-m','verl.model_merger','merge','--backend','fsdp','--local_dir',str(actor),'--target_dir',str(dst)],env=env,check=True)
        shards=sorted(actor.glob('model_world_size_4_rank_*.pt'));exports=sorted(dst.glob('*.safetensors'))
        assert len(shards)==4 and exports
        (ROOT/'merge_receipt.json').write_text(json.dumps({str(f):digest(f) for f in shards+exports},indent=2))
    for task in TASKS:
        for state in ('B0','short50'):
            workers=[]
            for lane in range(4):
                path=ROOT/f'eval-{state}-{task}-{lane}.log'
                with path.open('a') as f:
                    workers.append(subprocess.Popen([sys.executable,__file__,state,task,str(lane)],stdout=f,stderr=subprocess.STDOUT,
                        env=dict(env,PYTHONPATH=str(HERE.parent/'exploratory_selfrl_opd'),CUDA_VISIBLE_DEVICES=str(lane))))
            codes=[w.wait() for w in workers]
            if any(codes):raise RuntimeError((task,state,codes))
    summary()

if __name__=='__main__':
    if len(sys.argv)==1:run()
    else:lane_run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
