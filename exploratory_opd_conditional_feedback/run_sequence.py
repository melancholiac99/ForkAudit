"""Resume verified stages of the 2048-token B/C experiment on four GPUs."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
BASE = Path('/run/selfrl').resolve()
ROOT = BASE.parent/'conditional-feedback'
SHORT = BASE.parent/'short-prefix-opd'
VP = HERE.parent/'.runtime/venvs/verl-agent-20bd331b/bin/python'
EP = '/mnt/data/ForkAudit/math-opsd/conda-env/bin/python'
TASKS = ('math500', 'aime24', 'aime25')


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda:f.read(8<<20), b''):
            h.update(block)
        return h.hexdigest()


def verified(root, state, task, lane):
    path = root/'evaluation'/state/task/f'{lane}.jsonl.gz'
    receipt = path.with_suffix('.receipt.json')
    if not receipt.exists():
        return False
    record = json.loads(receipt.read_text())
    n = 500 if task == 'math500' else 30
    samples = 2 if task == 'math500' else 12
    if record['rows'] != len(range(lane,n,4))*samples or sha(path) != record['sha256']:
        raise ValueError(f'Invalid receipt {receipt}')
    return True


def work():
    while not all(verified(SHORT,state,'math500',lane) for state in ('B0','short50') for lane in range(4)):
        time.sleep(10)
    # Release any teardown-only vLLM workers before FSDP claims all devices.
    while subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip():
        time.sleep(5)
    while not (HERE/'frozen_results.json').exists():
        if subprocess.run(['systemctl','is-active','--quiet','cf-frozen-diagnostic']).returncode:
            raise RuntimeError('Frozen diagnostic stopped without a result')
        time.sleep(5)
    # All baseline MATH receipts exist and the incumbent B0 AIME25 engines exited.
    # Reload the controller with the revised dataset list before C unlocks AIME25.
    subprocess.run(['systemctl','restart','short-prefix-long-eval'],check=True)
    for smoke in (True, False):
        for arm in ('B','C'):
            stage = ROOT/arm/('smoke' if smoke else 'formal')
            if not (stage/'verified.json').exists():
                subprocess.run([str(VP),str(HERE/'train.py'),arm,'--execute']+
                               (['--smoke'] if smoke else []),check=True)
    for arm in ('B','C'):
        stage = ROOT/arm/'formal'
        actor = stage/'checkpoints/global_step_50/actor'
        dst = stage/'export50'
        receipt = stage/'export.json'
        if not receipt.exists():
            subprocess.run([str(VP),'-m','verl.model_merger','merge','--backend','fsdp',
                            '--local_dir',str(actor),'--target_dir',str(dst)],check=True,
                           env=dict(os.environ,PYTHONPATH=str(stage/'backend'),HF_HUB_OFFLINE='1'))
            weights = sorted(dst.glob('*.safetensors'))
            if not weights:
                raise RuntimeError(f'Missing exported weights for {arm}')
            receipt.write_text(json.dumps({p.name:sha(p) for p in weights},indent=2))
    # Finish AIME25 on the baseline before sharing these GPUs with candidate evaluation.
    while not (SHORT/'final.json').exists():
        if subprocess.run(['systemctl','is-active','--quiet','short-prefix-long-eval']).returncode:
            raise RuntimeError('Baseline evaluation stopped before summary')
        time.sleep(5)
    link = ROOT/'student'
    if not link.exists():
        link.symlink_to(BASE/'student',target_is_directory=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(eval_lane,range(4)))
    summarize()


def eval_lane(lane):
    for task in TASKS:
        for arm in ('B','C'):
            if verified(ROOT,arm,task,lane):
                continue
            with (ROOT/f'eval-{arm}-{task}-{lane}.log').open('a') as log:
                p = subprocess.Popen([EP,__file__,arm,task,str(lane)],stdout=log,stderr=subprocess.STDOUT,
                                     start_new_session=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(lane),
                                     HF_HUB_OFFLINE='1',TMPDIR=str(BASE/'tmp'),XDG_CACHE_HOME=str(BASE/'cache')))
                while p.poll() is None:
                    if verified(ROOT,arm,task,lane):
                        try:
                            p.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            os.killpg(p.pid,signal.SIGKILL)
                            p.wait()
                        break
                    time.sleep(5)
                if not verified(ROOT,arm,task,lane):
                    raise RuntimeError((arm,task,lane,p.returncode))


def shard(arm,task,lane):
    sys.path.insert(0,str(HERE.parent/'exploratory_selfrl_opd'))
    import benchmark
    benchmark.ROOT=ROOT
    benchmark.model_path=lambda _: ROOT/arm/'formal/export50'
    benchmark.shard(arm,task,lane)


def summarize():
    import numpy as np
    rng=np.random.default_rng(20261124)
    result={}
    macro={}
    for task in TASKS:
        n, k = (500,2) if task=='math500' else (30,12)
        draw=rng.integers(n,size=(10000,n))
        model_stats={}
        estimates={}
        for label,state,root in [('B0','B0',SHORT),('A','short50',SHORT),('B','B',ROOT),('C','C',ROOT)]:
            rows=[]
            for lane in range(4):
                assert verified(root,state,task,lane)
                with gzip.open(root/'evaluation'/state/task/f'{lane}.jsonl.gz','rt') as f:
                    rows.extend(map(json.loads,f))
            rows.sort(key=lambda r:(r['question'],r['sample']))
            assert [(r['question'],r['sample']) for r in rows]==[(i,j) for i in range(n) for j in range(k)]
            scores=np.array([r['correct'] for r in rows]).reshape(n,k).mean(1)
            estimates[label]=scores
            model_stats[label]=dict(accuracy=float(scores.mean()),mean_tokens=float(np.mean([r['length'] for r in rows])),
                natural=float(np.mean([r['finish']=='stop' for r in rows])),cap=float(np.mean([r['finish']=='length' for r in rows])),
                missing=float(np.mean([not r['answer'] for r in rows])),budgets={b:float(np.mean([r['budget_accuracy'][b] for r in rows])) for b in rows[0]['budget_accuracy']})
        pairs={}
        for a,b in [('A','B0'),('B','B0'),('C','B0'),('B','A'),('C','A'),('C','B')]:
            d=estimates[a]-estimates[b]
            boot=d[draw].mean(1)*100
            key=f'{a}-{b}'
            pairs[key]=dict(pp=100*float(d.mean()),ci=np.percentile(boot,[2.5,97.5]).tolist())
            if task!='math500':
                macro.setdefault(key,[]).append((pairs[key]['pp'],boot))
        result[task]=dict(models=model_stats,paired=pairs)
    result['two_aime_macro']={k:dict(pp=float(np.mean([v[0] for v in vals])),ci=np.percentile(
        np.mean([v[1] for v in vals],axis=0),[2.5,97.5]).tolist()) for k,vals in macro.items()}
    (ROOT/'final.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    if len(sys.argv)==1:
        work()
    else:
        shard(sys.argv[1],sys.argv[2],int(sys.argv[3]))
