import json
import os
import shutil
import subprocess
from pathlib import Path

pilot = Path.home() / '.local/share/ForkAudit/momentum-pilot10'
root = pilot.with_name('momentum-formal50')
root.mkdir(exist_ok=True)
assert not (root / 'driver.jsonl').exists()
backend = root / 'backend'
shutil.copytree(pilot / 'backend', backend, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
def patch(path, original, replacement):
    source = path.read_text()
    assert source.count(original) == 1
    path.write_text(source.replace(original, replacement))

patch(backend / 'verl/trainer/ppo/ray_trainer.py',
      'self.global_steps % self.config.trainer.save_freq == 0', 'self.global_steps in (10, 25, 50)')
manager = backend / 'verl/utils/checkpoint/fsdp_checkpoint_manager.py'
patch(manager, 'self.should_save_optimizer and (global_step % 100 == 0 or global_step == 1)', 'self.should_save_optimizer')
short = Path('/tmp/opd-m50')
if not short.exists():
    short.symlink_to(root)
assert short.resolve() == root
config = json.loads((pilot / 'config.json').read_text())
args = [a.replace(str(pilot), str(root)).replace('/tmp/opd-m10', str(short)) for a in config['argv']]
for key, value in {'trainer.total_training_steps':'50', 'actor_rollout_ref.actor.checkpoint.save_contents':'[model,optimizer,extra]'}.items():
    idx, = [i for i,a in enumerate(args) if a.startswith(key + '=')]
    args[idx] = key + '=' + value
for name in ('tmp','cache','hf'):
    (root/name).mkdir(exist_ok=True)
config['argv'] = args
(root / 'config.json').write_text(json.dumps(config, indent=2))
env = dict(os.environ, CUDA_VISIBLE_DEVICES='0,1,2,3', OPD_FIXED_MOMENTUM_LR=str(config['alpha']),
           GRAFT_RUN=str(root), PYTHONPATH=str(backend)+':'+str(Path(args[1]).parent), HF_HUB_OFFLINE='1',
           WANDB_MODE='disabled', VERL_FILE_LOGGER_PATH=str(root/'driver.jsonl'), TMPDIR=str(root/'tmp'),
           XDG_CACHE_HOME=str(root/'cache'), HF_HOME=str(root/'hf'), OPD_MIN_FREE_GB='15')
with (root/'launch.log').open('a') as log:
    subprocess.run(args, env=env, cwd=Path(args[1]).parents[2], stdout=log, stderr=subprocess.STDOUT, check=True)
