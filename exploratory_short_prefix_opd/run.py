"""Run both isolated profiles and a fresh short-prefix baseline, preserving receipts."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

BASE=Path('/run/selfrl').resolve()
ROOT=BASE.parent/'short-prefix-opd'
ROOT.mkdir(exist_ok=True)
PY=Path('/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python')

def swap(p,old,new):
    s=p.read_text()
    assert s.count(old)==1,(p,old)
    p.write_text(s.replace(old,new))

def run(cap,steps):
    out=ROOT/(f'profile-{cap}' if steps==3 else 'baseline-2048')
    out.mkdir(exist_ok=True)
    receipt=out/'receipt.json'
    if receipt.exists():return
    if (out/'training_log.jsonl').exists():raise RuntimeError(f'Inspect interrupted attempt at {out}')
    vendor=out/'backend'
    shutil.copytree(BASE/'runtime/verl-full',vendor,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    driver=vendor/'verl/trainer/ppo/ray_trainer.py'
    s=driver.read_text();a=s.index('                        # --- C_align diagnostic:');b=s.index('                        # --- Top-K Metrics Analysis',a)
    driver.write_text(s[:a]+s[b:])
    workers=vendor/'verl/workers/fsdp_workers.py'
    old='        await self.rollout.update_weights(per_tensor_param, peft_config=peft_config, base_sync_done=self.base_sync_done)'
    swap(workers,old,'        import time\n        torch.cuda.synchronize()\n        sync_start = time.perf_counter()\n'+old+'\n        torch.cuda.synchronize()\n        self.short_weight_sync = time.perf_counter() - sync_start')
    swap(workers,'        timing_generate = reduce_timing(timing_generate)','        timing_generate["weight_sync"] = self.short_weight_sync\n        timing_generate = reduce_timing(timing_generate)')
    rollout=vendor/'verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py'
    swap(rollout,'                    response.append(response_ids)','                    if output.outputs[sample_id].finish_reason == "length":\n                        assert len(response_ids) == padding_max_length\n                    response.append(response_ids)')
    short=Path('/run')/('short-opd-'+out.name)
    if not short.exists():short.symlink_to(out,target_is_directory=True)
    assert short.resolve()==out
    cmd=json.loads((BASE/'formal/argv.json').read_text())
    opts={'data.max_response_length':cap,'trainer.total_training_steps':steps,'trainer.save_freq':25 if steps==50 else -1,
          'trainer.resume_mode':'disable','trainer.default_local_dir':out/'checkpoints','trainer.validation_data_dir':out/'validation',
          'hydra.run.dir':out/'hydra','+ray_kwargs.ray_init._temp_dir':short/'ray'}
    for key,val in opts.items():
        i,=[i for i,arg in enumerate(cmd) if arg.startswith(key+'=')]
        cmd[i]=f'{key}={val}'
    env=dict(os.environ,PYTHONPATH=str(vendor)+os.pathsep+str(Path(cmd[1]).parent),VERL_FILE_LOGGER_PATH=str(out/'training_log.jsonl'),
        TMPDIR=str(BASE/'tmp'),HF_HOME=str(BASE/'hf-cache'),XDG_CACHE_HOME=str(BASE/'cache'),MPLCONFIGDIR=str(BASE/'cache/mpl'),
        WANDB_MODE='disabled',HF_HUB_OFFLINE='1')
    (out/'argv.json').write_text(json.dumps(cmd,indent=2))
    start=time.monotonic()
    with (out/'launch.log').open('a') as f:
        subprocess.run(cmd,cwd=Path(cmd[1]).parents[2],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    rows=[json.loads(l) for l in (out/'training_log.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows]==list(range(1,steps+1))
    keys=['timing_s/step','timing_s/gen','timing_s/generate_sequences','timing_s/weight_sync','timing_s/compute_log_prob',
          'timing_s/compute_rm_score','timing_s/update_actor','selfrl/response_tokens','selfrl/length','selfrl/natural_eos','selfrl/peak_allocated_bytes']
    for r in rows:
        assert 0<r['data']['selfrl/response_tokens']<=64*cap and r['data']['selfrl/parameter_move_l2']>0
    if steps==50:
        for n in (25,50):
            assert len(list((out/f'checkpoints/global_step_{n}/actor').glob('model_world_size_4_rank_*.pt')))==4
    receipt.write_text(json.dumps(dict(cap=cap,steps=steps,wall_seconds=time.monotonic()-start,
        first={k:rows[0]['data'][k] for k in keys},warm_mean={k:statistics.mean(r['data'][k] for r in rows[1:]) for k in keys}),indent=2)+'\n')

if __name__=='__main__':
    for cap,steps in [(1024,3),(2048,3),(2048,50)]:run(cap,steps)
