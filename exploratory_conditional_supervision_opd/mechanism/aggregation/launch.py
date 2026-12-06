import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'one_step'))
from run import BASE, RUN as PREVIOUS, patch

source = PREVIOUS.parent/'sign-energy'
stage = sys.argv[1]
assert stage in ('base', 'A25')
run = PREVIOUS.parent/'aggregation'/stage
run.mkdir(parents=True, exist_ok=True)
assert not (run/'energy.jsonl').exists()
vendor = run/'backend'
shutil.copytree(source/'backend', vendor, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
shutil.copy2(HERE/'diagnostic.py', vendor)
shutil.copy2(HERE.parent/'one_step/results.json',run/'one_step.json')
driver = vendor/'verl/trainer/ppo/ray_trainer.py'
actor = vendor/'verl/workers/actor/dp_actor.py'
for file in (actor, driver):
    file.write_text(file.read_text().replace(str(source), str(run)))
patch(actor,'layout(self,model_inputs,log_prob_for_loss)','layout(self,model_inputs,log_prob_for_loss,loss,arm)')
short = Path('/tmp/ag-'+stage)
if not short.exists():
    short.symlink_to(run)
assert short.resolve() == run
args = [x.replace(str(PREVIOUS),str(run)).replace('/tmp/once-aceg/',str(short)+'/')
        for x in json.loads((PREVIOUS/'argv.json').read_text())]
if stage == 'A25':
    shard_manifest = json.loads((HERE.parents[2]/'exploratory_short_prefix_opd/checkpoint_manifest.json').read_text())['model_shards']['25']
    for path, digest in shard_manifest.items():
        with open(path,'rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest() == digest
    checkpoint = Path(next(iter(shard_manifest))).parent
    patch(driver,'        self._load_checkpoint()',f'        self.actor_rollout_wg.load_checkpoint({str(checkpoint)!r})')
    args.append('actor_rollout_ref.actor.checkpoint.load_contents=[model]')
env = dict(os.environ, PYTHONPATH=str(vendor)+os.pathsep+str(Path(args[1]).parent),
           HF_HUB_OFFLINE='1', VERL_FILE_LOGGER_PATH=str(run/'driver.jsonl'),
           TMPDIR=str(BASE/'tmp'), WANDB_MODE='disabled', XDG_CACHE_HOME=str(BASE/'cache'),
           HF_HOME=str(BASE/'hf-cache'), MPLCONFIGDIR=str(BASE/'cache/mpl'))
(run/'argv.json').write_text(json.dumps(args,indent=2))
start = time.monotonic()
subprocess.run(args,cwd=Path(args[1]).parents[2],env=env,check=True)
(run/'timing.json').write_text(json.dumps({'elapsed_seconds':time.monotonic()-start,'allocated_gpus':4}))
