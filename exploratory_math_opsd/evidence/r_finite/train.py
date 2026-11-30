import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/data/ForkAudit/math-opsd')
STORE=Path('/mnt/data3/ForkAudit/r-finite-training')
OUT=STORE/'R-Finite'
SOURCE=STORE/'source'
sys.path.insert(0,str(HERE.parents[1]))
from launch import sha, validate_checkpoint


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    alias=ROOT/'run/R-Finite'
    if not alias.exists():
        alias.symlink_to(OUT,target_is_directory=True)
    assert alias.resolve()==OUT
    previous=ROOT/'run/R/checkpoint-100'
    assert sha(previous/'adapter_model.safetensors')=='605f675f76ac2edd996fab5bdf2eeb110bb3879bc740729230a6e4355d3805f7'
    for path in sorted(OUT.glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1])):
        previous=path
    k=int(previous.name.split('-')[-1])
    validate_checkpoint(previous,k)
    files=[previous/'adapter_model.safetensors',previous/'scheduler.pt',previous/'trainer_state.json',
           previous/f'global_step{k}/mp_rank_00_model_states.pt']
    for i in range(4):
        files.extend([previous/f'rng_state_{i}.pth',previous/f'global_step{k}/bf16_zero_pp_rank_{i}_mp_rank_00_optim_states.pt'])
    receipt={str(f.relative_to(previous)):sha(f) for f in files}
    (OUT/f'input-{k}.json').write_text(json.dumps(receipt,indent=2))
    shutil.copytree(ROOT/'source',SOURCE,dirs_exist_ok=True,ignore=shutil.ignore_patterns('.git','__pycache__'))
    for name in ('objective.py','runtime.py'):
        shutil.copy(HERE/name,SOURCE/name)
    for file,anchor,repl in [
        ('opsd_trainer.py','        # Get batch-level prompt lengths','        from runtime import finite_loss\n        return finite_loss(self, model, inputs, return_outputs)\n'),
        ('opsd_train.py','    trainer.train(resume_from_checkpoint=','    from runtime import Monitor\n    trainer.add_callback(Monitor(trainer))\n')]:
        p=SOURCE/file
        text=p.read_text()
        assert text.count(anchor)==1
        p.write_text(text.replace(anchor,repl+anchor))
    return previous,k


if __name__=='__main__':
    previous,k=prepare()
    cmd=['bash','scripts/run_opsd_1b.sh','--stop_after_updates','200','--seed','42','--data_seed','42',
         '--vllm_gpu_memory_utilization','.20','--save_only_model','false','--local_train_glob',
         str(ROOT/'datasets/train/data/*.parquet'),'--resume_from_checkpoint',str(previous)]
    env=dict(os.environ,OPSD_ARM='R-Finite',OPSD_OUTPUT=str(OUT),OPSD_MODEL=str(ROOT/'models/Qwen3-1.7B'))
    if k<200:
        with (OUT/'train.log').open('a') as f:
            subprocess.run(cmd,cwd=SOURCE,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    for k in (125,150,175,200):
        p=OUT/f'checkpoint-{k}'
        validate_checkpoint(p,k)
        assert len(list((p/f'global_step{k}').glob('*optim_states.pt')))==4 and (p/'scheduler.pt').is_file()
