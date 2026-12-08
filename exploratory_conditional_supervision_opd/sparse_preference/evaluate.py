"""Export both step-50 weights and run the archived long-budget and fixed-prefix evaluations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
import queue
import re
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np

from runtime_common import BASE, HERE, ROOT, VOL, save, sha

sys.path.insert(0, str(HERE.parent))
import run_sequence as hist

ARMS = ('Direct-1','Functional-1')
EXPORT = Path(os.environ.get('SPARSE_EXPORT_ROOT','/run/sparse-opd-exports'))


def export(arm):
    run = ROOT/arm
    receipt = json.loads((run/'verified.json').read_text())
    dest = EXPORT/arm
    manifest = run/'export.json'
    if manifest.exists():
        for name, digest in json.loads(manifest.read_text()).items():
            assert sha(dest/name) == digest
        return
    subprocess.run([hist.VP,'-m','verl.model_merger','merge','--backend','fsdp','--local_dir',
                    Path(receipt['checkpoints'])/'global_step_50/actor','--target_dir',dest],
                   env=dict(os.environ,PYTHONPATH=str(run/'backend')), check=True)
    weights = {p.name:sha(p) for p in dest.glob('*.safetensors')}
    assert weights
    save(manifest,weights)


def shard(arm, task, lane):
    local_runtime = Path(os.environ.get('SPARSE_EVAL_RUNTIME','/mnt/data4/ForkAudit/sparse-preference-v1/runtime'))
    if (local_runtime/'cache/vllm').is_dir() and (local_runtime/'tmp').is_dir():
        os.environ.update(VLLM_CACHE_ROOT=str(local_runtime/'cache/vllm'), TMPDIR=str(local_runtime/'tmp'))
    sys.path.insert(0, str(HERE.parents[1]/'exploratory_selfrl_opd'))
    import benchmark
    benchmark.ROOT = ROOT
    benchmark.model_path = lambda _: EXPORT/arm
    benchmark.shard(arm,task,lane,compression_level=1)


def historical_seconds(log):
    try:
        finish = datetime.fromtimestamp(log.stat().st_mtime)
        match = re.search(r'\b(\d\d:\d\d:\d\d)\b', log.read_text())
        if match:
            start = datetime.combine(finish.date(), datetime.strptime(match[1], '%H:%M:%S').time())
            return (finish - start).seconds
    except (OSError, ValueError):
        pass
    return 0


def evaluation_jobs():
    jobs = []
    for arm in ARMS:
        for task in hist.TASKS:
            for shard_id in range(4):
                if hist.verified(ROOT,arm,task,shard_id):
                    continue
                log = VOL/'functional-only'/f'eval-{task}-{shard_id}.log'
                jobs.append((historical_seconds(log), arm, task, shard_id))
    return sorted(jobs,reverse=True)


def lane(index, jobs):
    while True:
        try:
            _, arm, task, shard_id = jobs.get_nowait()
        except queue.Empty:
            return
        with (ROOT/f'{arm}-{task}-{shard_id}.log').open('a') as log:
            proc = subprocess.Popen([hist.EP,__file__,'--shard',arm,task,str(shard_id)],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(index),HF_HUB_OFFLINE='1',
                             TMPDIR=str(BASE/'tmp'),XDG_CACHE_HOME=str(BASE/'cache')),
                    stdout=log,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    if hist.verified(ROOT,arm,task,shard_id):
                        proc.terminate()
            assert hist.verified(ROOT,arm,task,shard_id), (arm,task,shard_id,proc.returncode)


def summarize():
    settings = {'Base':(hist.SHORT,'B0'),'A':(hist.SHORT,'short50'),
                'F':(VOL/'functional-only','Functional-only'), **{arm:(ROOT,arm) for arm in ARMS}}
    rng = np.random.default_rng(20261124)
    metrics, samples, questions = {}, {}, {}
    for task in hist.TASKS:
        n,k = (500,2) if task=='math500' else (30,12)
        draws = rng.integers(n,size=(10000,n))
        metrics[task],samples[task],questions[task] = {},{},{}
        prompts = {}
        grader = None
        for label,(root,state) in settings.items():
            vals = np.full((n,k,3),np.nan)
            for i in range(4):
                assert hist.verified(root,state,task,i)
                path = root/'evaluation'/state/task/f'{i}.jsonl.gz'
                receipt = json.loads(path.with_suffix('.receipt.json').read_text())
                if grader is None:
                    grader = receipt['grader_sha256']
                assert receipt['grader_sha256'] == grader
                if label in ARMS:
                    assert receipt['weight_files'] == json.loads((ROOT/label/'export.json').read_text())
                with gzip.open(path,'rt') as f:
                    for line in f:
                        row=json.loads(line)
                        q,j=row['question'],row['sample']
                        assert q%4==i and np.isnan(vals[q,j,0])
                        assert row['seed']==1001+q
                        if q not in prompts:
                            prompts[q] = row['prompt_ids']
                        assert row['prompt_ids'] == prompts[q]
                        vals[q,j] = [row['correct'],row['length'],not row['answer']]
            assert np.isfinite(vals).all()
            avg = vals.mean(1)
            metrics[task][label] = dict(zip(('accuracy','length','missing'),avg.mean(0)))
            questions[task][label] = avg.tolist()
            samples[task][label] = np.r_[avg[:,0].mean(),avg[draws,0].mean(1)]
    metrics['macro'] = {arm:{k:(metrics['aime24'][arm][k]+metrics['aime25'][arm][k])/2
                              for k in ('accuracy','length','missing')} for arm in settings}
    samples['macro'] = {arm:(samples['aime24'][arm]+samples['aime25'][arm])/2 for arm in settings}
    for task,v in samples.items():
        def pp(x):
            return dict(value_pp=100*x[0],ci95_pp=(100*np.quantile(x[1:],[.025,.975])).tolist())
        sparse_diff = v['Functional-1']-v['Direct-1']
        dense_diff = v['F']-v['A']
        metrics[task]['Functional-1_minus_Direct-1'] = pp(sparse_diff)
        metrics[task]['F_minus_A'] = pp(dense_diff)
        metrics[task]['sparse_minus_dense_difference'] = pp(sparse_diff-dense_diff)
        for arm in ARMS:
            gain = v[arm]-v['Base']
            metrics[task][arm]['gain'] = pp(gain)
            for ref in ('A','F'):
                denom = (v[ref]-v['Base'])[0]
                metrics[task][arm]['retention_vs_'+ref] = dict(reference_gain_pp=100*denom,
                                                         ratio=gain[0]/denom if denom else None,
                                                         sparse_minus_reference=pp(v[arm]-v[ref]))
    save(HERE/'task_results.json',metrics)
    save(HERE/'per_question.json',questions)


def main():
    for arm in ARMS:
        export(arm)
    jobs = queue.Queue()
    for job in evaluation_jobs():
        jobs.put(job)
    link = ROOT/'student'
    if not link.exists():
        link.symlink_to(BASE/'student')
    panel_lock = threading.Lock()
    scored = set()
    def panel_then_lane(index):
        if index < len(ARMS):
            arm = ARMS[index]
            subprocess.run([sys.executable,HERE/'panel.py','--forward',arm,'--model',EXPORT/arm],
                        check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(index)))
            with panel_lock:
                scored.add(arm)
                last = len(scored) == len(ARMS)
            if last:
                subprocess.run([sys.executable,HERE/'panel.py'],check=True)
        lane(index,jobs)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(panel_then_lane,range(4)))
    summarize()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--shard',nargs=3)
    p.add_argument('--export',choices=ARMS)
    args = p.parse_args()
    if args.export:
        export(args.export)
    elif args.shard:
        shard(args.shard[0],args.shard[1],int(args.shard[2]))
    else:
        main()
