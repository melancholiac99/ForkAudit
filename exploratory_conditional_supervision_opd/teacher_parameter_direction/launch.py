import json, os, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VOL = Path('/mnt/data3/ForkAudit/fork-branched-opd')
WORK = Path('/dev/shm/opd-param-direction')
def launch(mode):
    WORK.mkdir(exist_ok=True)
    ref = VOL/'fr-gradient/base'
    run = Path('/tmp/opd-dir-'+mode)
    run.mkdir(exist_ok=True)
    backend = run/'backend'
    shutil.copytree(ref/'backend', backend, dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    driver = backend/'verl/trainer/ppo/ray_trainer.py'
    code = driver.read_text().replace(str(ref),str(run))
    if mode=='capture':
        old=f"reward_tensor = attach(batch,reward_tensor,'{run}')"
        assert old in code
        code=code.replace(old,old+f"\n                            import torch as save_torch\n                            save_torch.save({{k:batch.batch[k].cpu() for k in ('input_ids','attention_mask','response_mask','position_ids','student_top_k_ids','student_top_k_log_probs','teacher_on_student_log_probs')}},'{WORK}/batch.pt')\n                            return")
    else:
        shutil.copy2(HERE/'compare_grad.py', backend/'diagnostic.py')
        actor=backend/'verl/workers/actor/dp_actor.py'
        actor.write_text(actor.read_text().replace(str(ref),str(run)))
    driver.write_text(code)
    shutil.copy2(ref/'expected_batch.json',run/'expected_batch.json')
    src=VOL/'functional-only/base'
    args=[x.replace(str(src),str(run)).replace('/tmp/func-base',str(run)) for x in json.loads((src/'argv.json').read_text())]
    base=VOL/'selfrl-opd'
    env=dict(os.environ,PYTHONPATH=str(backend)+':'+str(Path(args[1]).parent),HF_HUB_OFFLINE='1',WANDB_MODE='disabled',OPD_MIN_FREE_GB='0.25',VERL_FILE_LOGGER_PATH=str(run/'driver.jsonl'),TMPDIR=str(base/'tmp'),XDG_CACHE_HOME=str(base/'cache'),HF_HOME=str(base/'hf-cache'))
    with (run/'launch.log').open('w') as f:
        subprocess.run(args,cwd=Path(args[1]).parents[2],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__': launch(sys.argv[1])
