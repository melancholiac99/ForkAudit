"""Replay the long AdamW arm with resumable checkpoints and evaluate its learning curve."""
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import BASE, EVAL, PYTHON, ROOT, replace
from finish import hist, run

src = ROOT/'8192/adam'
dest = ROOT/'adam25'
backend = dest/'backend'
script = str(Path(__file__).resolve())


def train():
    dest.mkdir(exist_ok=True)
    if not backend.exists():
        shutil.copytree(src/'backend', backend, ignore=shutil.ignore_patterns('__pycache__'))
        replace(backend/'verl/utils/checkpoint/fsdp_checkpoint_manager.py',
                'if self.should_save_optimizer and (global_step % 100 == 0 or global_step == 1):',
                'if self.should_save_optimizer:')
    from checkpoint_io import patch
    patch(backend)
    short = Path('/tmp/lr25a')
    if not short.exists():
        short.symlink_to(dest)
    assert short.resolve() == dest
    argv = [s.replace(str(src),str(dest)).replace('/tmp/lr8192adam',str(short)) for s in json.loads((src/'argv.json').read_text())]
    for key,value in [('trainer.total_training_steps',25),('trainer.max_actor_ckpt_to_keep',5)]:
        i, = [i for i,s in enumerate(argv) if s.startswith(key+'=')]
        argv[i] = f'{key}={value}'
    for name in ('cache','hf','tmp'):
        (dest/name).mkdir(exist_ok=True)
    (dest/'argv.json').write_text(json.dumps(argv, indent=2))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0,1',GRAFT_RUN=str(dest),HF_HUB_OFFLINE='1',WANDB_MODE='disabled',
             PYTHONPATH=str(backend)+':'+str(Path(argv[1]).parent),VERL_FILE_LOGGER_PATH=str(dest/'driver.jsonl'),
             TMPDIR=str(dest/'tmp'),XDG_CACHE_HOME=str(dest/'cache'),HF_HOME=str(dest/'hf'),OPD_MIN_FREE_GB='0.25')
    with (dest/'launch.log').open('a') as log:
        subprocess.run(argv, cwd=Path(argv[1]).parents[2],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    for step in range(5,26,5):
        actor=dest/f'checkpoints/global_step_{step}/actor'
        for rank in range(2):
            assert (actor/f'optim_world_size_2_rank_{rank}.pt').stat().st_size>0


def evaluate():
    if not (dest/'student').exists():
        (dest/'student').symlink_to(BASE/'student')
    for step in (25,15,20):
        model=dest/'export'/str(step)
        if not (model/'verified.json').exists():
            subprocess.run([PYTHON,'-m','verl.model_merger','merge','--backend','fsdp','--local_dir',
                            str(dest/f'checkpoints/global_step_{step}/actor'),'--target_dir',str(model)],
                           env=dict(os.environ,PYTHONPATH=str(backend),HF_HUB_OFFLINE='1'),check=True)
            (model/'verified.json').write_text(json.dumps({'model.safetensors':hist.sha(model/'model.safetensors')}))
        def worker(gpu):
            for year in ('aime24','aime25'):
                for lane in (gpu+2,gpu):
                    if not hist.verified(dest,str(step),year,lane):
                        run([EVAL,script,str(step),year,str(lane)],dest/f'{step}-{year}-{lane}.log',str(gpu))
                    assert hist.verified(dest,str(step),year,lane)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(worker,(0,1)))
    (dest/'completed.json').write_text('{"steps":[15,20,25]}\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'exploratory_selfrl_opd'))
        import benchmark
        benchmark.ROOT=dest
        benchmark.shard(sys.argv[1],sys.argv[2],int(sys.argv[3]),compression_level=1)
    else:
        train()
        evaluate()
