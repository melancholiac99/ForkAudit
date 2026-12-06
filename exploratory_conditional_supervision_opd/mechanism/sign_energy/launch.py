import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'one_step'))
from run import BASE, RUN as PREVIOUS, patch

RUN = PREVIOUS.parent / 'sign-energy'
vendor = RUN / 'backend'
RUN.mkdir(exist_ok=True)
assert not (RUN / 'energy.jsonl').exists()
shutil.copytree(PREVIOUS / 'backend', vendor, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
shutil.copy2(HERE / 'diagnostic.py', vendor)
actor = vendor / 'verl/workers/actor/dp_actor.py'
driver = vendor / 'verl/trainer/ppo/ray_trainer.py'
patch(driver, f'attach(batch,reward_tensor,{str(PREVIOUS)!r})', f'attach(batch,reward_tensor,{str(RUN)!r})')
patch(driver, 'from replay import drive', 'from diagnostic import drive')
patch(driver, 'drive(self.actor_rollout_wg,batch)', f'drive(self.actor_rollout_wg,batch,{str(RUN)!r})')
patch(actor,'from measure import before,logits,finish','from diagnostic import before,layout,finish')
patch(actor,'before(self,arm)','before(self)')
patch(actor,'logits(self,log_prob_for_loss,loss,model_inputs)','layout(self,model_inputs,log_prob_for_loss)')
patch(actor,f'finish(self,arm,{str(PREVIOUS)!r})',f'finish(self,arm,{str(RUN)!r})')
short = Path('/tmp/kappa-opd')
if not short.exists():
    short.symlink_to(RUN)
assert short.resolve() == RUN
args = [x.replace(str(PREVIOUS), str(RUN)).replace('/tmp/once-aceg/',str(short)+'/')
        for x in json.loads((PREVIOUS / 'argv.json').read_text())]
env = dict(os.environ, PYTHONPATH=str(vendor)+os.pathsep+str(Path(args[1]).parent),
           HF_HUB_OFFLINE='1', VERL_FILE_LOGGER_PATH=str(RUN/'driver.jsonl'),
           TMPDIR=str(BASE/'tmp'), WANDB_MODE='disabled', XDG_CACHE_HOME=str(BASE/'cache'),
           HF_HOME=str(BASE/'hf-cache'), MPLCONFIGDIR=str(BASE/'cache/mpl'))
subprocess.run(args, cwd=Path(args[1]).parents[2], env=env, check=True)
