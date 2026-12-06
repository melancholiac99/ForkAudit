import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
VOL=Path('/mnt/data3/ForkAudit/fork-branched-opd')
BASE=VOL/'selfrl-opd'
RUN=VOL/'one-step-aceg'
SOURCE=VOL/'conditional-mechanism/E/smoke'


def patch(file,old,new):
    text=file.read_text()
    assert text.count(old)==1,(file,old)
    file.write_text(text.replace(old,new))


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    assert not (RUN/'gram.jsonl').exists()
    vendor=RUN/'backend'
    shutil.copytree(SOURCE/'backend',vendor,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    for name in ('measure','replay'):
        shutil.copy2(HERE/(name+'.py'),vendor/(name+'.py'))
    driver=vendor/'verl/trainer/ppo/ray_trainer.py'
    patch(driver,'from compressed_runtime import apply','from replay import attach')
    patch(driver,f"apply(batch, reward_tensor, self.global_steps, 'E', '{SOURCE}')",f'attach(batch,reward_tensor,{str(RUN)!r})')
    patch(driver,'actor_output = self.actor_rollout_wg.update_actor(batch)','from replay import drive\n                            actor_output = drive(self.actor_rollout_wg,batch)')
    worker=vendor/'verl/workers/fsdp_workers.py'
    patch(worker,'            self.actor_lr_scheduler.step()','            assert "once_arm" in data.meta_info')
    patch(vendor/'selfrl_chunked_head.py','        return torch.cat(cols, dim=-1)',
          '        if not teacher and ids is not None and torch.is_grad_enabled():\n            with torch.no_grad():\n                cols.append(lp.double().scatter(-1,chosen,-torch.inf).exp().norm(dim=-1,keepdim=True).float())\n        return torch.cat(cols, dim=-1)')
    actor=vendor/'verl/workers/actor/dp_actor.py'
    patch(actor,'    def update_policy(self, data: DataProto):','    def update_policy(self, data: DataProto):\n        from measure import before,logits,finish\n        arm=data.meta_info["once_arm"]\n        before(self,arm)')
    patch(actor,'                        log_prob_for_loss = topk_log_probs','                        assert topk_log_probs.shape[-1]==17\n                        model_inputs["once_tail"]=topk_log_probs[..., -1].detach()\n                        log_prob_for_loss = topk_log_probs[..., :16]')
    pivot='                    loss.backward()\n\n                    micro_batch_metrics["actor/pg_loss"]'
    patch(actor,pivot,'                    logits(self,log_prob_for_loss,loss,model_inputs)\n'+pivot)
    patch(actor,'                grad_norm = self._optimizer_step()',f'                grad_norm=finish(self,arm,{str(RUN)!r})')
    cmd=json.loads((SOURCE/'argv.json').read_text())
    short=Path('/tmp/once-aceg')
    if not short.exists():short.symlink_to(RUN)
    assert short.resolve()==RUN
    for key,val in {'trainer.default_local_dir':RUN/'checkpoints','trainer.validation_data_dir':RUN/'validation',
                    'hydra.run.dir':RUN/'hydra','+ray_kwargs.ray_init._temp_dir':short/'ray'}.items():
        i,=[i for i,arg in enumerate(cmd) if arg.startswith(key+'=')]
        cmd[i]=f'{key}={val}'
    cmd.append('+ray_kwargs.ray_init.object_store_memory=1200000000')
    (RUN/'argv.json').write_text(json.dumps(cmd,indent=2))
    env=dict(os.environ,PYTHONPATH=str(vendor)+os.pathsep+str(Path(cmd[1]).parent),HF_HUB_OFFLINE='1',
             VERL_FILE_LOGGER_PATH=str(RUN/'training_log.jsonl'),TMPDIR=str(BASE/'tmp'),WANDB_MODE='disabled',
             XDG_CACHE_HOME=str(BASE/'cache'),HF_HOME=str(BASE/'hf-cache'),MPLCONFIGDIR=str(BASE/'cache/mpl'))
    subprocess.run(cmd,cwd=Path(cmd[1]).parents[2],env=env,check=True)
    receipts = [json.loads(line)['arm'] for line in (RUN/'gram.jsonl').read_text().splitlines()]
    assert receipts == ['A', 'C', 'G', 'E']
    for rank in range(4):
        for kind in ('gradient', 'update'):
            (RUN/f'temp-{kind}-rank{rank}.pt').unlink()


if __name__=='__main__':
    main()
