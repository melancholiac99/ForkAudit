import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/data5/ForkAudit/gen2-training')
HIST=HERE.parent/'training'
FORMAL=Path('/mnt/data4/ForkAudit/graft-A/formal')


def run(arm):
    assert arm in ('budget','fixed')
    dest=ROOT/arm
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'completed.json').exists():
        return
    backend=dest/'backend'
    shutil.copytree(FORMAL/'backend',backend,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy(HERE/'update.py',backend)
    shutil.copy(HERE.parent/'gen2_preflight/gen2_geometry.py',backend)
    actor=backend/'verl/workers/actor/dp_actor.py'
    code=actor.read_text()
    assert code.count('from graft import optimizer_step')==1
    actor.write_text(code.replace('from graft import optimizer_step','from update import optimizer_step'))
    short=Path('/tmp')/('g2-'+arm)
    if not short.exists():short.symlink_to(dest)
    assert short.resolve()==dest
    argv=[s.replace(str(FORMAL),str(dest)).replace('/tmp/agraft-formal',str(short)) for s in json.loads((HIST/'formal_argv.json').read_text())]
    options={'trainer.n_gpus_per_node':'2','+ray_kwargs.ray_init.num_gpus':'2',
             'actor_rollout_ref.actor.ppo_max_token_len_per_gpu':'8192',
             'actor_rollout_ref.rollout.gpu_memory_utilization':'0.35',
             'trainer.save_freq':'10','trainer.max_actor_ckpt_to_keep':'1',
             'trainer.resume_mode':'auto','actor_rollout_ref.actor.checkpoint.save_contents':'[model,optimizer,extra]'}
    for k,v in options.items():
        i=next(i for i,a in enumerate(argv) if a.split('=')[0]==k)
        argv[i]=k+'='+v
    for d in ('tmp','cache','hf'): (dest/d).mkdir(exist_ok=True)
    env=dict(os.environ,GRAFT_RUN=str(dest),OPD_GEN2_ARM=arm,CUDA_VISIBLE_DEVICES='0,1',HF_HUB_OFFLINE='1',WANDB_MODE='disabled',
             PYTHONPATH=str(backend)+':'+str(Path(argv[1]).parent),VERL_FILE_LOGGER_PATH=str(dest/'driver.jsonl'),
             TMPDIR=str(dest/'tmp'),XDG_CACHE_HOME=str(dest/'cache'),HF_HOME=str(dest/'hf'),OPD_MIN_FREE_GB='0.25')
    (dest/'argv.json').write_text(json.dumps(argv,indent=2))
    with (dest/'launch.log').open('a') as log:
        subprocess.run(argv,env=env,cwd=Path(argv[1]).parents[2],stdout=log,stderr=subprocess.STDOUT,check=True)
    steps={json.loads(l)['step'] for l in (dest/'driver.jsonl').read_text().splitlines()}
    assert set(range(1,51))<=steps and (dest/'checkpoints/global_step_50/actor').is_dir()
    (dest/'completed.json').write_text('{"steps":50}\n')

if __name__=='__main__':
    for arm in ('budget','fixed'):run(arm)
