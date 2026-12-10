"""Launch the two-card head-only Full Gram intervention on its own rollout stream."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
FORMAL=Path('/mnt/data4/ForkAudit/graft-A/formal')
ROOT=Path('/mnt/data5/ForkAudit/head-full-gram/formal')


def edit(path, old, new):
    s=path.read_text()
    assert s.count(old)==1,(path,old)
    path.write_text(s.replace(old,new))


def prepare():
    backend=ROOT/'backend'
    shutil.copytree(FORMAL/'backend',backend,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy(HERE/'head_update.py',backend)
    actor=backend/'verl/workers/actor/dp_actor.py'
    edit(actor,'from graft import optimizer_step','from head_update import optimizer_step')
    original='with compact_head(self.actor_module, input_ids_rmpad_rolled, support, top_k, logprob_temperature, calculate_entropy):'
    edit(actor,original,'''collect = None
                if torch.is_grad_enabled() and self.actor_optimizer is not None and "response_mask" in micro_batch:
                    valid = torch.zeros_like(attention_mask, dtype=torch.bool)
                    valid[:, -response_length-1:-1] = micro_batch["response_mask"].bool()
                    collect = valid.reshape(-1)[indices]
                '''+original.replace('calculate_entropy):','calculate_entropy, collect=collect):'))
    compact=next(backend.rglob('selfrl_chunked_head.py'))
    edit(compact,'temp, entropy, teacher=False):','temp, entropy, teacher=False, collect=None):')
    edit(compact,'        h = hidden.squeeze(0)','        from head_update import capture\n        capture(hidden, collect)\n        h = hidden.squeeze(0)')
    trainer=backend/'verl/trainer/ppo/ray_trainer.py'
    edit(trainer,'self.global_steps % self.config.trainer.save_freq == 0','self.global_steps in (5,10,25,50)')
    short=Path('/tmp/fullgram-a')
    if not short.exists():short.symlink_to(ROOT)
    assert short.resolve()==ROOT
    argv=[s.replace(str(FORMAL),str(ROOT)).replace('/tmp/agraft-formal',str(short)) for s in json.loads((HERE.parents[1]/'training/formal_argv.json').read_text())]
    keys={'trainer.n_gpus_per_node':'2','+ray_kwargs.ray_init.num_gpus':'2',
          'actor_rollout_ref.actor.ppo_max_token_len_per_gpu':'8192','actor_rollout_ref.rollout.gpu_memory_utilization':'0.35',
          'trainer.save_freq':'5','trainer.max_actor_ckpt_to_keep':'4','trainer.resume_mode':'auto',
          'actor_rollout_ref.actor.checkpoint.save_contents':'[model,optimizer,extra]'}
    for k,v in keys.items():
        i,=(i for i,s in enumerate(argv) if s.split('=')[0]==k)
        argv[i]=k+'='+v
    for folder in ('tmp','cache','hf'):(ROOT/folder).mkdir(exist_ok=True)
    (ROOT/'argv.json').write_text(json.dumps(argv,indent=2))
    return argv


def main():
    argv=prepare()
    if '--prepare' in sys.argv:return
    if (ROOT/'completed.json').exists():return
    while True:
        used=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        if len(used.split())==2 and max(map(int,used.split()))<1200 and subprocess.run(
                ['systemctl','--user','is-active','--quiet','opd-gen2-evaluate']).returncode:break
        time.sleep(30)
    env=dict(os.environ,GRAFT_RUN=str(ROOT),CUDA_VISIBLE_DEVICES='0,1',HF_HUB_OFFLINE='1',WANDB_MODE='disabled',
             PYTHONPATH=str(ROOT/'backend')+':'+str(Path(argv[1]).parent),VERL_FILE_LOGGER_PATH=str(ROOT/'driver.jsonl'),
             TMPDIR=str(ROOT/'tmp'),XDG_CACHE_HOME=str(ROOT/'cache'),HF_HOME=str(ROOT/'hf'),OPD_MIN_FREE_GB='0.25')
    with (ROOT/'launch.log').open('a') as log:
        subprocess.run(argv,env=env,cwd=Path(argv[1]).parents[2],stdout=log,stderr=subprocess.STDOUT,check=True)
    logs=[json.loads(s) for s in (ROOT/'geometry.jsonl').read_text().splitlines()]
    assert {r['step'] for r in logs}==set(range(1,51))
    assert all(abs(r['actual_kl']-r['target_kl'])<=max(1e-13,1.01e-5*r['target_kl']) for r in logs)
    assert all((ROOT/f'checkpoints/global_step_{s}/actor').is_dir() for s in (5,10,25,50))
    (ROOT/'completed.json').write_text('{"steps":50}\n')


if __name__=='__main__':main()
