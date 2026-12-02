import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/data/ForkAudit/math-opsd')
WORK=Path('/mnt/data3/ForkAudit/fork-branched-opd/clip-weight-target')

sys.path.insert(0,str(HERE.parents[1]))
from launch import validate_checkpoint, sha, save


def link(alias,dest):
    dest.mkdir(parents=True,exist_ok=True)
    try:
        alias.symlink_to(dest,target_is_directory=True)
    except FileExistsError:
        pass
    assert alias.resolve()==dest


def train(arm,end):
    assert arm in ('R-WeightOnly','R-TargetOnly') and end==100
    OUT=WORK/arm
    link(ROOT/'run'/arm,OUT)
    cfg=json.loads((HERE/'config.json').read_text())
    src=OUT/'source'
    shutil.copytree(ROOT/'source',src,dirs_exist_ok=True,ignore=shutil.ignore_patterns('.git','__pycache__'))
    for f in ('objective.py','runtime.py'):
        shutil.copy(HERE/f,src/f)
    for name in ('metrics','audit_inputs'):
        (OUT/name).mkdir(exist_ok=True)
    script=src/'scripts/run_opsd_1b.sh'
    launch=script.read_text()
    assert launch.count('--num_processes 4')==1 and launch.count('--gradient_accumulation_steps 2')==2
    script.write_text(launch.replace('--num_processes 4','--num_processes 2').replace('--gradient_accumulation_steps 2','--gradient_accumulation_steps 4').replace('--logging_steps 2','--logging_steps 1'))
    p=src/'opsd_trainer.py'
    text=p.read_text()
    for anchor,add in [('        # Get batch-level prompt lengths','        from runtime import loss\n        return loss(self, model, inputs, return_outputs)\n'),
        ('            completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]\n\n            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:\n                # Slice completions','            from runtime import capture\n            capture(self, all_outputs)\n')]:
        assert text.count(anchor)==1
        text=text.replace(anchor,add+anchor)
    p.write_text(text)
    cmd=['bash','scripts/run_opsd_1b.sh','--stop_after_updates',str(end),'--seed',str(cfg['seed']),'--data_seed',str(cfg['data_seed']),
        '--local_train_glob',str(ROOT/'datasets/train/data/*.parquet'),'--vllm_gpu_memory_utilization','0.20','--save_only_model','false']
    env=dict(os.environ,OPSD_ARM=arm,OPSD_MODEL=str(ROOT/'models/Qwen3-1.7B'),OPSD_OUTPUT=str(OUT))
    checkpoints=sorted(OUT.glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
    start_step=0
    if checkpoints:
        previous=checkpoints[-1]
        start_step=int(previous.name.split('-')[-1])
        validate_checkpoint(previous,start_step)
        assert (previous/'scheduler.pt').is_file()
        assert all((previous/f'rng_state_{i}.pth').is_file() for i in range(2))
        assert len(list((previous/f'global_step{start_step}').glob('*optim_states.pt')))==2
        cmd+=['--resume_from_checkpoint',str(previous)]

    if start_step<end:
        # Keep interrupted attempt logs; re-run only steps after the saved state.
        for path in OUT.glob('stats-*.jsonl'):
            lines=path.read_text().splitlines()
            parsed=[json.loads(line) for line in lines if line]
            keep=[row for row in parsed if row['step']<=start_step]
            assert len(keep)==start_step*4
            if len(keep)!=len(parsed):
                shutil.copyfile(path,OUT/f'interrupted-{time.time_ns()}-{path.name}')
                tmp=path.with_suffix('.tmp')
                tmp.write_text(''.join(json.dumps(row)+'\n' for row in keep))
                tmp.replace(path)
        with (OUT/'train.log').open('a') as log:
            subprocess.run(cmd,cwd=src,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
    hashes={}
    for k in range(25,end+1,25):
        ck=OUT/f'checkpoint-{k}'
        validate_checkpoint(ck,k)
        assert (ck/'scheduler.pt').is_file() and all((ck/f'rng_state_{i}.pth').is_file() for i in range(2))
        assert len(list((ck/f'global_step{k}').glob('*optim_states.pt')))==2
        hashes[k]=sha(ck/'adapter_model.safetensors')
    save(OUT/'trained.json',dict(adapters=hashes,command=cmd,source_sha256=sha(ROOT/'source/opsd_trainer.py')))


if __name__=='__main__':
    train(sys.argv[1],int(sys.argv[2]))
