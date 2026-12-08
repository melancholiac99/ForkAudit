import json, os, shutil, subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent
VOL=Path('/mnt/data3/ForkAudit/fork-branched-opd')
run=Path('/tmp/opd-cross-function')
run.mkdir(exist_ok=True)
shutil.copy2(HERE.parents[1]/'functional_only/cross_prompt_gradient/results.json',run/'historical.json')
src=VOL/'fr-gradient/base'
backend=run/'backend'
shutil.copytree(src/'backend',backend,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
for name in ('verl/workers/actor/dp_actor.py','verl/trainer/ppo/ray_trainer.py'):
    f=backend/name
    f.write_text(f.read_text().replace(str(src),str(run)))
shutil.copy2(HERE/'native_hook.py',backend/'diagnostic.py')
shutil.copy2(src/'expected_batch.json',run/'expected_batch.json')
hist=VOL/'functional-only/base'
args=[x.replace(str(hist),str(run)).replace('/tmp/func-base',str(run)) for x in json.loads((hist/'argv.json').read_text())]
base=VOL/'selfrl-opd'
env=dict(os.environ,PYTHONPATH=str(backend)+':'+str(Path(args[1]).parent),HF_HUB_OFFLINE='1',WANDB_MODE='disabled',OPD_MIN_FREE_GB='0.25',VERL_FILE_LOGGER_PATH=str(run/'driver.jsonl'),TMPDIR=str(base/'tmp'),XDG_CACHE_HOME=str(base/'cache'),HF_HOME=str(base/'hf-cache'))
with (run/'launch.log').open('a') as f:
    subprocess.run(args,cwd=Path(args[1]).parents[2],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
