import os,sys,shutil,json,subprocess,tempfile
from pathlib import Path
root=Path(__file__).resolve().parent
train=root.parent/'momentum-50'
k=int(sys.argv[1]);assert k in (10,25)
assert (root/f'verified-{k}.json').exists()
out=root/f'capture-{k}'
out.mkdir()
vendor=out/'backend'
shutil.copytree(train/'backend',vendor,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
shutil.copyfile(root/'capture_hooks.py',vendor/'qwen_momentum_step.py')
driver=vendor/'verl/trainer/ppo/ray_trainer.py'
x=driver.read_text()
old='                    # Pop unused keys to save memory before PPO update'
assert x.count(old)==1
x=x.replace(old,'                    from qwen_momentum_step import save_batch\n                    save_batch(batch, self.global_steps)\n'+old)
compile(x,str(driver),'exec');driver.write_text(x)
ray=tempfile.mkdtemp(prefix='fa-r-',dir='/tmp')
opts=json.loads((train/'argv.json').read_text())
overrides={'data.train_files':root/'new.parquet','actor_rollout_ref.model.path':root.parent/f'eval-step{k}/momentum-fp32','reward_model.model.path':Path('/dev/shm/forkaudit-scale/Qwen3-4B-Non-Thinking-RL-Math-Step500'),'trainer.validation_data_dir':out/'validation','trainer.save_freq':-1,'trainer.total_training_steps':2,'trainer.default_local_dir':out/'no-save','+ray_kwargs.ray_init._temp_dir':ray,'hydra.run.dir':out/'hydra','trainer.experiment_name':f'capture-frozen-{k}'}
argv=[sys.executable,opts[1]]
for item in opts[2:]:
    key,val=item.split('=',1)
    argv.append(f'{key}={overrides.get(key,val)}')
assert set(overrides)<={x.split('=',1)[0] for x in argv[2:]}
(out/'argv.json').write_text(json.dumps(argv,indent=2)+'\n')
envroot=Path(sys.executable).parent.parent
runtime=Path(opts[1]).parent
inc=envroot/'python-dev/usr/include'
env=dict(os.environ,PATH=str(envroot/'bin')+':'+os.environ['PATH'],PYTHONPATH=str(vendor)+':'+str(runtime),
    OPD_OPTIMIZER_ARM='momentum',OPD_OPTIMIZER_RUN=str(out),VERL_FILE_LOGGER_PATH=str(out/'driver.jsonl'),
    HF_HUB_OFFLINE='1',TMPDIR=ray,XDG_CACHE_HOME=str(out/'cache'),HF_HOME='/root/data/forkaudit/huggingface',
    OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',CPATH=f'{inc}/python3.12:{inc}',CUDA_VISIBLE_DEVICES='0,1,2,3',
    CUDA_HOME='/usr/local/cuda',HYDRA_FULL_ERROR='1',VLLM_CACHE_ROOT=str(root/'vllm-cache'),WANDB_MODE='disabled')
with (out/'capture.log').open('w') as log:
    subprocess.run(argv,cwd=runtime.parents[1],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
for i in (1,2):
    assert (out/f'panel-{i}.pt').stat().st_size>0
    assert all((out/f'grad-{i}-{rank}.pt').stat().st_size>0 for rank in range(4))
assert not list(out.glob('no-save/global_step*'))
(out/'done').write_text('captured two independent gradients without parameter updates\n')
