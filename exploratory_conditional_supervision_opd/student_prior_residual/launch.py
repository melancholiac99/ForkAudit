import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'mechanism/one_step'))
from run import BASE, RUN as HISTORICAL, patch

stage=sys.argv[1]
assert stage in ('base','A25')
source=HISTORICAL.parent/'candidate-sampling'/stage
run=HISTORICAL.parent/'student-prior-residual'/stage
run.mkdir(parents=True,exist_ok=True)
assert not (run/'raw.jsonl').exists()
vendor=run/'backend'
shutil.copytree(source/'backend',vendor,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copy2(vendor/'diagnostic.py',vendor/'reference_metrics.py')
shutil.copy2(HERE/'objective.py',vendor/'residual_objective.py')
shutil.copy2(HERE/'diagnostic.py',vendor/'diagnostic.py')
head=vendor/'selfrl_chunked_head.py'
patch(head,'lp.scatter(-1,chosen,-torch.inf).logsumexp','lp.scatter(-1,chosen[:,:2],-torch.inf).logsumexp')
shutil.copy2(source/'batch.json',run/'expected_batch.json')
ref=json.loads((HERE.parent/'mechanism/aggregation/results.json').read_text())[stage]['signals']['A']
(run/'reference.json').write_text(json.dumps(dict(logit=ref['logit'],gradient=ref['aggregate'])))
actor=vendor/'verl/workers/actor/dp_actor.py'
driver=vendor/'verl/trainer/ppo/ray_trainer.py'
for file in (actor,driver):
    file.write_text(file.read_text().replace(str(source),str(run)))
short=Path('/tmp/spr-'+stage)
if not short.exists():
    short.symlink_to(run)
assert short.resolve()==run
args=[x.replace(str(source),str(run)).replace('/tmp/cs-'+stage+'/',str(short)+'/')
      for x in json.loads((source/'argv.json').read_text())]
(run/'argv.json').write_text(json.dumps(args,indent=2))
env=dict(os.environ,PYTHONPATH=str(vendor)+os.pathsep+str(Path(args[1]).parent),HF_HUB_OFFLINE='1',
         VERL_FILE_LOGGER_PATH=str(run/'driver.jsonl'),TMPDIR=str(BASE/'tmp'),WANDB_MODE='disabled',
         XDG_CACHE_HOME=str(BASE/'cache'),HF_HOME=str(BASE/'hf-cache'),MPLCONFIGDIR=str(BASE/'cache/mpl'))
start=time.monotonic()
subprocess.run(args,cwd=Path(args[1]).parents[2],env=env,check=True)
(run/'timing.json').write_text(json.dumps(dict(elapsed_s=time.monotonic()-start,gpus=4)))
