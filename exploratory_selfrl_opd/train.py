"""Isolate and render the pinned authors' veRL run. Execution is explicit."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from assets import ROOT

REF = Path(os.environ.get("SELFRL_REFERENCE","/mnt/data3/ForkAudit/opd-reference-20261205"))
REV = 'f541df287e96486cbce10863ca75bdc010fca360'
PYTHON = Path('/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python')

def replace_once(path,old,new):
    text=path.read_text()
    assert text.count(old)==1, (path,old)
    path.write_text(text.replace(old,new))

def command(smoke):
    assert subprocess.check_output(['git','-C',REF,'rev-parse','HEAD'],text=True).strip()==REV
    assert not subprocess.check_output(['git','-C',REF,'diff','HEAD','--'])
    sys.path.insert(0,str(REF))
    from opd.backends import backend_path
    from opd.config import load_recipe, render_overrides, merge_overrides
    official=backend_path('verl-full')
    vendor=ROOT/'runtime/verl-full'
    shutil.copytree(official,vendor,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    # Pass the teacher-derived token scores through directly, with no answer/verifier call.
    rollout_cfg=vendor/'verl/workers/config/rollout.py'
    replace_once(rollout_cfg,'    log_prob_top_k: int = 256','    seed: int = 0\n    log_prob_top_k: int = 256')
    driver=vendor/'verl/trainer/ppo/ray_trainer.py'
    replace_once(driver,'reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)',
                 'reward_tensor = batch.batch["rm_scores"].detach()\n                            from selfrl_diagnostics import score_metrics\n                            metrics.update(score_metrics(batch, reward_tensor))\n                            reward_extra_infos_dict = {}')
    replace_once(driver,'batch.batch["true_reward_score"] = reward_tensor',
                 'batch.batch["true_reward_score"] = torch.zeros_like(batch.batch["responses"], dtype=torch.float32)  # unused bookkeeping field')
    # Both covariance diagnostics require outcome labels and repeated rollouts.
    # This baseline has neither. Their shadow actor pass never feeds the update.
    source = driver.read_text()
    left = '                        # --- C_align diagnostic:'
    right = '                        # --- Top-K Metrics Analysis (Chunked) ---'
    assert source.count(left) == source.count(right) == 1
    start = source.index(left)
    end = source.index(right, start)
    driver.write_text(source[:start] + source[end:])
    shutil.copyfile(Path(__file__).with_name('diagnostics.py'),vendor/'selfrl_diagnostics.py')
    actor=vendor/'verl/workers/actor/dp_actor.py'
    replace_once(actor,'            self.actor_optimizer.step()','            from selfrl_diagnostics import optimizer_step\n            optimizer_step(self)')
    replace_once(actor,'self.actor_optimizer.zero_grad()\n        else:\n            from selfrl_diagnostics',
                 'raise FloatingPointError("nonfinite actor gradient")\n        else:\n            from selfrl_diagnostics')
    replace_once(actor,'{"actor/grad_norm": grad_norm.detach().item()}',
                 '{"actor/grad_norm": grad_norm.detach().item(), "selfrl/parameter_move_l2": self.selfrl_move, "selfrl/peak_allocated_bytes": torch.cuda.max_memory_allocated()}')
    replace_once(driver,'                logger.log(data=metrics, step=self.global_steps)',
                 '                from selfrl_diagnostics import response_metrics\n                metrics.update(response_metrics(batch,self.tokenizer))\n                logger.log(data=metrics, step=self.global_steps)')
    from chunked_head import adapt
    shutil.copyfile(Path(__file__).with_name('chunked_head.py'),vendor/'selfrl_chunked_head.py')
    adapt(actor, vendor/'verl/workers/fsdp_workers.py')
    checkpoint=vendor/'verl/utils/checkpoint/fsdp_checkpoint_manager.py'
    replace_once(checkpoint,'if self.should_save_optimizer:\n                    optimizer_state_dict',
                 'if self.should_save_optimizer and (global_step % 100 == 0 or global_step == 1):\n                    optimizer_state_dict')
    out=ROOT/('gpu-smoke' if smoke else 'formal')
    out.mkdir(exist_ok=True)
    vals=dict(REPO=str(REF),VENDOR=str(vendor),OUTPUT=str(out),STUDENT_MODEL=str(ROOT/'student'),
              TEACHER_MODEL=str(ROOT/'teacher'),TRAIN_DATA=str(ROOT/'train.parquet'),
              VAL_DATA=json.dumps([str(ROOT/'probe.parquet')]),RUN_NAME='SelfRL-OPD-JustRL-RKL16')
    base=render_overrides(load_recipe('r1_top16')['overrides'], vals)
    args=merge_overrides(base,['trainer.n_gpus_per_node=4','+ray_kwargs.ray_init.num_gpus=4',
         '+ray_kwargs.ray_init._temp_dir=/run/selfrl/'+out.name+'/ray','ray_kwargs.ray_init.num_cpus=16','trainer.total_epochs=2','data.seed=42',
         '+actor_rollout_ref.rollout.seed=42','trainer.val_before_train=False','trainer.test_freq=-1',
         'custom_reward_function.path=null','reward_model.micro_batch_size_per_gpu=1','actor_rollout_ref.model.lora_rank=0',
         'trainer.logger=[console,file]', 'trainer.save_freq='+('-1' if smoke else '25'),
         'trainer.resume_mode=disable' if smoke else 'trainer.resume_mode=auto',
         'trainer.total_training_steps='+('1' if smoke else '300')])
    latest=out/'checkpoints/latest_checkpointed_iteration.txt'
    if not smoke and latest.exists():
        full=sorted((p for p in latest.parent.glob('global_step_*') if int(p.name.split('_')[-1])%100==0 and
                     (p/'data.pt').exists() and len(list((p/'actor').glob('optim_world_size_4_rank_*.pt')))==4),
                    key=lambda p:int(p.name.split('_')[-1]))
        if not full:raise RuntimeError('Only model-only checkpoints exist; preserve the interrupted attempt before a fresh run.')
        args=merge_overrides(args,['trainer.resume_mode=resume_path','trainer.resume_from_path='+str(full[-1])])
    args=[a for a in args if not a.startswith('+data.apply_chat_template_kwargs.enable_thinking=')]
    env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(vendor),str(REF/'training/runtime')]),
             VERL_FILE_LOGGER_PATH=str(out/'training_log.jsonl'),TMPDIR=str(ROOT/'tmp'),
             HF_HOME=str(ROOT/'hf-cache'),OPD_MIN_FREE_GB='20',WANDB_MODE='disabled',
             XDG_CACHE_HOME=str(ROOT/'cache'),MPLCONFIGDIR=str(ROOT/'cache/mpl'),HF_HUB_OFFLINE='1')
    Path(env['TMPDIR']).mkdir(exist_ok=True)
    return [str(PYTHON),str(REF/'training/runtime/train_entry.py'),*args],env,out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',choices=['smoke','formal'],required=True)
    ap.add_argument('--execute',action='store_true')
    a=ap.parse_args()
    cmd,env,out=command(a.stage=='smoke')
    (out/'argv.json').write_text(json.dumps(cmd,indent=2)+'\n')
    if a.execute:
        from receipts import sha
        manifest=json.loads(Path(__file__).with_name('asset_manifest.json').read_text())
        audit=json.loads(Path(__file__).with_name('data_audit.json').read_text())
        for key in ('student','teacher'):
            assert sha(ROOT/key/'model.safetensors')==manifest[key]['model_sha256']
        for key,digest in audit['parquet_sha256'].items():
            assert sha(ROOT/(key+'.parquet'))==digest
        import torch
        if torch.cuda.device_count()!=4: raise SystemExit('Need the four assigned GPUs.')
        if a.stage=='formal' and not (ROOT/'gpu-smoke/verified.json').exists():
            raise SystemExit('Real smoke receipt required before formal training.')
        subprocess.run(cmd,cwd=REF,env=env,check=True)
    else:
        subprocess.run([*cmd,'--cfg','job','--resolve'],cwd=REF,env=env,check=True,
                       stdout=(out/'resolved.yaml').open('w'))
        print(out/'resolved.yaml')
