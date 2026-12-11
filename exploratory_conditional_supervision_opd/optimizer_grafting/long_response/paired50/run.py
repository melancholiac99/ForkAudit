"""Continue long AdamW and Grafting while retaining steps 25 and 50."""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from train import BASE, EVAL, PYTHON, ROOT, replace
from finish import hist, run
sys.path.insert(0,str(HERE.parent/'adam25'))
from checkpoint_io import patch

ADAM = ROOT/'adam25'
GRAFT = ROOT/'graft50'
STATUS = ROOT/'paired50-status'


def checkpoint(root, step, world=2):
    folder=root/'checkpoints'/f'global_step_{step}'
    return zipfile.is_zipfile(folder/'data.pt') and all(
        zipfile.is_zipfile(folder/'actor'/f'{name}_world_size_{world}_rank_{rank}.pt')
        for name in ('model','optim','extra_state') for rank in range(world))


def records(root):
    path=root/'driver.jsonl'
    return [json.loads(l)['step'] for l in path.read_text().splitlines()] if path.exists() else []


def handover():
    while subprocess.run(['systemctl','--user','is-active','--quiet','opd-long-adam25']).returncode==0:
        steps=records(ADAM)
        latest=ADAM/'checkpoints/latest_checkpointed_iteration.txt'
        if steps and latest.exists() and steps[-1]==int(latest.read_text()) and checkpoint(ADAM,steps[-1]):
            subprocess.run(['systemctl','--user','stop','opd-long-adam25'],check=True)
            break
        time.sleep(3)
    assert records(ADAM) and checkpoint(ADAM,records(ADAM)[-1])


def train(arm, root, world=2):
    if checkpoint(root,50,world) and records(root)[-1:]==[50]:
        return
    src=ROOT/'8192'/arm
    root.mkdir(exist_ok=True)
    backend=root/'backend'
    if not backend.exists():
        shutil.copytree(src/'backend',backend,ignore=shutil.ignore_patterns('__pycache__'))
        replace(backend/'verl/utils/checkpoint/fsdp_checkpoint_manager.py',
                'if self.should_save_optimizer and (global_step % 100 == 0 or global_step == 1):','if self.should_save_optimizer:')
    patch(backend)
    short=Path('/tmp/lr25a' if arm=='adam' else '/tmp/lr50g')
    if not short.exists():
        short.symlink_to(root)
    assert short.resolve()==root
    argv=[s.replace(str(src),str(root)).replace('/tmp/lr8192'+arm,str(short)) for s in json.loads((src/'argv.json').read_text())]
    for key,value in [('trainer.n_gpus_per_node',world),('+ray_kwargs.ray_init.num_gpus',world),('trainer.total_training_steps',50),('trainer.save_freq',25),('trainer.max_actor_ckpt_to_keep',2)]:
        i,=[i for i,s in enumerate(argv) if s.startswith(key+'=')]
        argv[i]=f'{key}={value}'
    for name in ('cache','hf','tmp'):
        (root/name).mkdir(exist_ok=True)
    (root/'argv50.json').write_text(json.dumps(argv,indent=2))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(map(str,range(world))),GRAFT_RUN=str(root),HF_HUB_OFFLINE='1',WANDB_MODE='disabled',
             PYTHONPATH=str(backend)+':'+str(Path(argv[1]).parent),VERL_FILE_LOGGER_PATH=str(root/'driver.jsonl'),
             TMPDIR=str(root/'tmp'),XDG_CACHE_HOME=str(root/'cache'),HF_HOME=str(root/'hf'),OPD_MIN_FREE_GB='0.25')
    with (root/'launch50.log').open('a') as log:
        subprocess.run(argv,cwd=Path(argv[1]).parents[2],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert records(root)==list(range(1,51)) and all(checkpoint(root,s,world) for s in (25,50))


def prepare_export(root,step):
    model=root/'export'/str(step)
    if not (root/'student').exists():
        (root/'student').symlink_to(BASE/'student')
    if not (model/'verified.json').exists():
        subprocess.run([PYTHON,'-m','verl.model_merger','merge','--backend','fsdp','--local_dir',
                        str(root/f'checkpoints/global_step_{step}/actor'),'--target_dir',str(model)],
                       env=dict(os.environ,PYTHONPATH=str(root/'backend'),HF_HUB_OFFLINE='1'),check=True)
        (model/'verified.json').write_text(json.dumps({'model.safetensors':hist.sha(model/'model.safetensors')}))


def evaluate(root,step,gpus=(0,1)):
    prepare_export(root,step)
    def worker(slot):
        for year in ('aime24','aime25'):
            for lane in range(slot,4,len(gpus)):
                if not hist.verified(root,str(step),year,lane):
                    run([EVAL,__file__,str(root),str(step),year,str(lane)],root/f'{step}-{year}-{lane}.log',str(gpus[slot]))
                assert hist.verified(root,str(step),year,lane)
    with ThreadPoolExecutor(len(gpus)) as pool:
        list(pool.map(worker,range(len(gpus))))


if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(HERE.parents[3]/'exploratory_selfrl_opd'))
        import benchmark
        benchmark.ROOT=Path(sys.argv[1])
        import fcntl
        lock = benchmark.ROOT / ('lane-'+'-'.join(sys.argv[2:5])+'.lock')
        with lock.open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            if not hist.verified(benchmark.ROOT,*sys.argv[2:4],int(sys.argv[4])):
                benchmark.shard(sys.argv[2],sys.argv[3],int(sys.argv[4]),compression_level=1,allow_final_aime25=True)
    else:
        if not (ADAM/'argv50.json').exists():
            STATUS.write_text('handover')
            handover()
        for arm,root in [('adam',ADAM),('graft',GRAFT)]:
            STATUS.write_text(arm+' train')
            train(arm,root)
            for step in (25,50):
                STATUS.write_text(f'{arm} eval {step}')
                evaluate(root,step)
        STATUS.write_text('complete')
