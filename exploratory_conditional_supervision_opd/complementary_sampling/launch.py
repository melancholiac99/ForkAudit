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
source=HISTORICAL.parent/'aggregation'/stage
run=HISTORICAL.parent/'candidate-sampling'/stage
run.mkdir(parents=True,exist_ok=True)
assert not (run/'raw.jsonl').exists()
vendor=run/'backend'
shutil.copytree(source/'backend',vendor,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
for name in ('diagnostic.py','sampling.py'):
    shutil.copy2(HERE/name,vendor/name)
shutil.copy2(source/'batch.json',run/'expected_batch.json')
ref=json.loads((HERE.parent/'mechanism/aggregation/results.json').read_text())[stage]['signals']['A']
(run/'reference.json').write_text(json.dumps(dict(logit=ref['logit'],gradient=ref['aggregate'])))
actor=vendor/'verl/workers/actor/dp_actor.py'
driver=vendor/'verl/trainer/ppo/ray_trainer.py'
for file in (actor,driver):
    file.write_text(file.read_text().replace(str(source),str(run)))
patch(driver,'from replay import attach','from diagnostic import attach')
patch(actor,'from diagnostic import before,layout,finish','from diagnostic import before,logits,finish')
patch(actor,'before(self)','before(self,arm)')
patch(actor,'layout(self,model_inputs,log_prob_for_loss,loss,arm)','logits(self,log_prob_for_loss,loss,model_inputs)')
short=Path('/tmp/cs-'+stage)
if not short.exists():
    short.symlink_to(run)
assert short.resolve()==run
args=[x.replace(str(source),str(run)).replace('/tmp/ag-'+stage+'/',str(short)+'/')
      for x in json.loads((source/'argv.json').read_text())]
(run/'argv.json').write_text(json.dumps(args,indent=2))
env=dict(os.environ,PYTHONPATH=str(vendor)+os.pathsep+str(Path(args[1]).parent),HF_HUB_OFFLINE='1',
         VERL_FILE_LOGGER_PATH=str(run/'driver.jsonl'),TMPDIR=str(BASE/'tmp'),WANDB_MODE='disabled',
         XDG_CACHE_HOME=str(BASE/'cache'),HF_HOME=str(BASE/'hf-cache'),MPLCONFIGDIR=str(BASE/'cache/mpl'))
start=time.monotonic()
subprocess.run(args,cwd=Path(args[1]).parents[2],env=env,check=True)
(run/'timing.json').write_text(json.dumps(dict(elapsed_s=time.monotonic()-start,gpus=4)))
