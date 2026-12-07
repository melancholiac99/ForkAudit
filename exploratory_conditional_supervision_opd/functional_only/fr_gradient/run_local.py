import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
VOL = Path('/mnt/data3/ForkAudit/fork-branched-opd')
for stage in ('base','A25'):
    run = VOL/'fr-local'/stage
    src = VOL/'fr-gradient'/stage
    run.mkdir(parents=True,exist_ok=True)
    backend = run/'backend'
    shutil.copytree(src/'backend',backend,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(src/'expected_batch.json',run/'expected_batch.json')
    shutil.copy2(HERE/'local_supervision.py',backend)
    driver = backend/'verl/trainer/ppo/ray_trainer.py'
    old = f"from diagnostic import attach\n                            reward_tensor = attach(batch,reward_tensor,'{src}')"
    code = driver.read_text()
    assert code.count(old)==1
    driver.write_text(code.replace(old,f"from local_supervision import compare\n                            compare(batch,reward_tensor,'{run}')\n                            return"))
    head = backend/'selfrl_chunked_head.py'
    old = '        if teacher or (ids is None and not torch.is_grad_enabled()):'
    code = head.read_text()
    assert code.count(old)==1
    head.write_text(code.replace(old,'        if not teacher and ids is None and not torch.is_grad_enabled():\n            cols.append(lp.double().scatter(-1,chosen,-torch.inf).exp().norm(dim=-1,keepdim=True).float())\n'+old))
    worker = backend/'verl/workers/fsdp_workers.py'
    code = worker.read_text()
    old = 'assert topk_log_probs.shape[-1]==17'
    assert code.count(old)==1
    worker.write_text(code.replace(old, 'assert topk_log_probs.shape[-1]==18\n                tensors["tail_l2"] = topk_log_probs[..., -2].contiguous()'))
    short = Path('/tmp')/('frl-'+stage)
    if not short.exists(): short.symlink_to(run)
    ref = VOL/'functional-only'/stage
    args = [x.replace(str(ref),str(run)).replace('/tmp/func-'+stage,str(short)) for x in json.loads((ref/'argv.json').read_text())]
    base = VOL/'selfrl-opd'
    env = dict(os.environ,PYTHONPATH=str(backend)+':'+str(Path(args[1]).parent),HF_HUB_OFFLINE='1',
               WANDB_MODE='disabled',OPD_MIN_FREE_GB='0.25',VERL_FILE_LOGGER_PATH=str(run/'driver.jsonl'),
               TMPDIR=str(base/'tmp'),XDG_CACHE_HOME=str(base/'cache'),HF_HOME=str(base/'hf-cache'))
    with (run/'launch.log').open('a') as log:
        subprocess.run(args,cwd=Path(args[1]).parents[2],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    shutil.copy2(run/'local.json',HERE/f'local_{stage}.json')
