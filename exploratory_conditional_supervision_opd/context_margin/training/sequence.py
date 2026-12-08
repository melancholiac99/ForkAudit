"""Run the two registered arms after the Oat source intervention releases the machine."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl
import json
import os
import subprocess
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
sys.path.insert(0,str(HERE.parents[1]))
import run_sequence as hist
ROOT=Path('/mnt/data4/ForkAudit/context-margin-50')
UPSTREAM=ROOT.parent/'oat-branch'
OAT=HERE.parents[1]/'residual_recovery/c_training_sources/oat_branch'
ARMS=('Mean','Difference')

def status(message):
    file=ROOT/'status.tmp'
    file.write_text(message+'\n')
    file.replace(ROOT/'status')
    print(message,flush=True)

def await_upstream():
    status('waiting for verified Oat/R1 results and four idle GPUs')
    stable=0
    while stable<2:
        if (UPSTREAM/'status').is_file() and (UPSTREAM/'status').read_text().startswith('complete;'):
            results=json.loads((OAT/'results.json').read_text())
            assert results['all']['pairs']==665
            with np.load(OAT/'responses.npz') as raw:
                for arm in ('R1','Oat'):
                    assert all(np.isfinite(raw[f'{arm}_{key}']).all() and len(raw[f'{arm}_{key}'])==665
                               for key in ('own','traj','full'))
            lines=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu',
                                          '--format=csv,noheader,nounits'],text=True).splitlines()
            stable=stable+1 if len(lines)==4 and all(m<800 and u<5 for m,u in (map(int,l.split(',')) for l in lines)) else 0
        if stable<2: time.sleep(45)

def run(*args,env=None):
    subprocess.run(args,check=True,env=dict(os.environ,**(env or {})))

def train(arm,stage):
    folder=ROOT/f'cm-{arm}-{stage}'
    receipt=folder/'verified.json'
    if not receipt.exists():
        if (folder/'driver.jsonl').exists() or (folder/'checkpoints').exists():
            # Prior partial attempt has exited; retain its operations and logs for diagnosis.
            folder.rename(folder.with_name(folder.name+f'.incomplete-{time.time_ns()}'))
        status(f'{arm} {stage}')
        run(sys.executable,HERE/'train.py',arm,stage,'--root',ROOT,'--execute')
    steps=1 if stage=='smoke' else 50
    assert json.loads(receipt.read_text())==dict(arm=arm,steps=steps)
    rows=[json.loads(line) for line in (folder/'driver.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows]==list(range(1,steps+1))
    for row in rows:
        v=row['data']
        assert v['margin/pairs']>0 and all(np.isfinite(v[k]) and v[k]>0 for k in ('actor/grad_norm','selfrl/parameter_move_l2'))
    if stage=='formal':
        assert len(list((folder/'checkpoints/global_step_50/actor').glob('model_world_size_4_rank_*.pt')))==4

def export(arm):
    folder=ROOT/f'cm-{arm}-formal'
    dest=ROOT/'export'/arm
    if not (dest/'ready.json').exists():
        run(sys.executable,'-m','verl.model_merger','merge','--backend','fsdp','--local_dir',
            folder/'checkpoints/global_step_50/actor','--target_dir',dest,env={'PYTHONPATH':str(folder/'backend')})
        weights={p.name:hist.sha(p) for p in dest.glob('*.safetensors')}
        assert weights and (dest/'config.json').exists()
        (dest/'ready.json').write_text(json.dumps(weights))
    assert all(hist.sha(dest/n)==v for n,v in json.loads((dest/'ready.json').read_text()).items())

def lane(gpu):
    for arm in ARMS:
        for task in hist.TASKS:
            if hist.verified(ROOT,arm,task,gpu):continue
            args=[hist.EP,HERE/'task_eval.py','--root',ROOT,'--shard',arm,task,str(gpu),'--model',ROOT/'export'/arm]
            with (ROOT/f'{arm}-{task}-{gpu}.log').open('a') as log:
                proc=subprocess.Popen(args,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT)
                while proc.poll() is None:
                    try:proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        if hist.verified(ROOT,arm,task,gpu):proc.terminate()
                assert hist.verified(ROOT,arm,task,gpu),(arm,task,gpu,proc.returncode)

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        await_upstream()
        for arm in ARMS:
            for stage in ('smoke','formal'): train(arm,stage)
        status('both 50-step receipts verified; exporting')
        for arm in ARMS: export(arm)
        status('fixed panel evaluation')
        for arm in ARMS:
            if not (ROOT/'panel'/f'{arm}.npz').exists():
                run(sys.executable,HERE/'panel.py','--forward',arm,'--model',ROOT/'export'/arm,'--cache',ROOT/'panel',
                    env={'CUDA_VISIBLE_DEVICES':'0'})
        run(sys.executable,HERE/'panel.py','--cache',ROOT/'panel','--output',ROOT/'panel_results.json')
        status('long benchmark shards')
        if not (ROOT/'student').exists():(ROOT/'student').symlink_to(hist.BASE/'student')
        with ThreadPoolExecutor(4) as pool:list(pool.map(lane,range(4)))
        with (ROOT/'task_results.partial').open('w') as output:
            subprocess.run([sys.executable,HERE/'task_eval.py','--root',ROOT],stdout=output,check=True)
        (ROOT/'task_results.partial').replace(ROOT/'task_results.json')
        status('complete: both training arms, held-out panel and long benchmarks verified')

if __name__=='__main__':main()
