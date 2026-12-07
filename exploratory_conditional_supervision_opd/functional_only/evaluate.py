import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from launch import HERE, BASE, ROOT
sys.path.insert(0,str(HERE.parent))
import run_sequence as hist

EXPORT=Path('/mnt/data3/ForkAudit/functional-only-export50')
ARM='Functional-only'


def lane(index):
    for task in hist.TASKS:
        if hist.verified(ROOT,ARM,task,index):
            continue
        with (ROOT/f'eval-{task}-{index}.log').open('a') as log:
            proc=subprocess.Popen([hist.EP,__file__,task,str(index)],
                                  env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(index),HF_HUB_OFFLINE='1',
                                           TMPDIR=str(BASE/'tmp'),XDG_CACHE_HOME=str(BASE/'cache')),
                                  stdout=log,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    if hist.verified(ROOT,ARM,task,index):
                        proc.terminate()
            assert hist.verified(ROOT,ARM,task,index),(index,task,proc.returncode)


def summarize():
    import numpy as np
    rng=np.random.default_rng(20261124)
    arms={'Base':(hist.SHORT,'B0'),'A':(hist.SHORT,'short50'),ARM:(ROOT,ARM)}
    tasks={}
    samples={}
    per_question={}
    for task in hist.TASKS:
        n,k=(500,2) if task=='math500' else (30,12)
        draws=rng.integers(n,size=(10000,n))
        tasks[task]={}
        samples[task]={}
        per_question[task]={}
        for label,(root,state) in arms.items():
            scores=np.full((n,k),np.nan)
            lengths=[]
            missing=[]
            budgets={}
            for i in range(4):
                assert hist.verified(root,state,task,i)
                with gzip.open(root/'evaluation'/state/task/f'{i}.jsonl.gz','rt') as f:
                    for line in f:
                        row=json.loads(line)
                        q,j=row['question'],row['sample']
                        assert q%4==i and np.isnan(scores[q,j])
                        scores[q,j]=row['correct']
                        lengths.append(row['length'])
                        missing.append(not row['answer'])
                        for b,acc in row['budget_accuracy'].items():
                            budgets.setdefault(b,[]).append(acc)
            assert np.isfinite(scores).all()
            v=scores.mean(1)
            tasks[task][label]=dict(accuracy=v.mean(),mean_length=np.mean(lengths),missing_rate=np.mean(missing),
                                   offline_accuracy={b:np.mean(x) for b,x in budgets.items()})
            samples[task][label]=v[draws].mean(1)
            per_question[task][label]=v.tolist()
    tasks['macro']={}
    samples['macro']={}
    for label in arms:
        samples['macro'][label]=(samples['aime24'][label]+samples['aime25'][label])/2
        tasks['macro'][label]=dict(accuracy=np.mean([tasks[t][label]['accuracy'] for t in ('aime24','aime25')]))
    for task,vals in samples.items():
        pts={label:tasks[task][label]['accuracy'] for label in arms}
        def contrasts(v):
            gain=v[ARM]-v['Base']
            return {'F-Base':gain,'F-A':v[ARM]-v['A'],'retention_contrast':gain-.7*(v['A']-v['Base'])}
        tasks[task]['paired_pp']={key:[100*contrasts(pts)[key],*np.percentile(100*x,[2.5,97.5]).tolist()]
                                   for key,x in contrasts(vals).items()}
    (HERE/'per_question.json').write_text(json.dumps(per_question))
    (HERE/'results.json').write_text(json.dumps(tasks,indent=2))


def main():
    assert (ROOT/'formal/verified.json').is_file()
    link=ROOT/'student'
    if not link.exists():
        link.symlink_to(BASE/'student')
    receipt=ROOT/'formal/export.json'
    if not receipt.exists():
        checkpoint=Path('/dev/shm/functional-only-50/global_step_50/actor')
        assert len(list(checkpoint.glob('model_world_size_4_rank_*.pt')))==4
        subprocess.run([hist.VP,'-m','verl.model_merger','merge','--backend','fsdp','--local_dir',checkpoint,
                        '--target_dir',EXPORT],check=True,env=dict(os.environ,PYTHONPATH=str(ROOT/'formal/backend')))
        weights={p.name:hist.sha(p) for p in EXPORT.glob('*.safetensors')}
        assert weights
        receipt.write_text(json.dumps(weights))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lane,range(4)))
    summarize()
    from functional_archive import archive
    archive()


if __name__=='__main__':
    if len(sys.argv)==3:
        sys.path.insert(0,str(HERE.parents[1]/'exploratory_selfrl_opd'))
        import benchmark
        benchmark.ROOT=ROOT
        benchmark.model_path=lambda _:EXPORT
        benchmark.shard(ARM,sys.argv[1],int(sys.argv[2]))
    else:
        main()
