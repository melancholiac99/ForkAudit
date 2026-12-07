"""Launch the historical full-parameter actor with paired anchor sampling."""
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path('/mnt/data3/ForkAudit/fork-branched-opd')
SOURCE = ROOT/'conditional-supervision/D/formal'
BASE = ROOT/'selfrl-opd'


def launch(arm):
    assert arm in ('I-Anchor', 'Residual')
    run = ROOT/'student-prior-residual'/arm/'formal'
    run.mkdir(parents=True, exist_ok=True)
    if (run/'verified.json').exists():
        return
    assert not (run/'training_log.jsonl').exists(), 'Inspect partial run before retry'
    backend = run/'backend'
    shutil.copytree(SOURCE/'backend', backend, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
    driver = backend/'verl/trainer/ppo/ray_trainer.py'
    old = f"apply(batch, reward_tensor, self.global_steps, 'D', '{SOURCE}')"
    text = driver.read_text()
    assert text.count(old) == 1
    driver.write_text(text.replace(old, f"apply(batch, reward_tensor, self.global_steps, '{arm}', '{run}')"))
    head = backend/'selfrl_chunked_head.py'
    old = 'lp.scatter(-1,chosen,-torch.inf).logsumexp'
    text = head.read_text()
    assert text.count(old) == 1
    head.write_text(text.replace(old, 'lp.scatter(-1,chosen[:,:2],-torch.inf).logsumexp'))
    shutil.copy2(HERE/'train_runtime.py', backend/'compressed_runtime.py')
    shutil.copy2(HERE/'objective.py', backend/'residual_objective.py')
    short = Path('/tmp')/('spr50-'+arm)
    if not short.exists():
        short.symlink_to(run)
    assert short.resolve() == run
    cmd = [x.replace(str(SOURCE), str(run)).replace('/tmp/cs-D-formal/',str(short)+'/')
           for x in json.loads((SOURCE/'argv.json').read_text())]
    assert 'trainer.total_training_steps=50' in cmd and 'trainer.save_freq=25' in cmd
    cmd[cmd.index('trainer.save_freq=25')] = 'trainer.save_freq=50'
    (run/'argv.json').write_text(json.dumps(cmd,indent=2))
    env = dict(os.environ, PYTHONPATH=str(backend)+os.pathsep+str(Path(cmd[1]).parent),
               VERL_FILE_LOGGER_PATH=str(run/'training_log.jsonl'),HF_HUB_OFFLINE='1',WANDB_MODE='disabled',
               OPD_MIN_FREE_GB='8',TMPDIR=str(BASE/'tmp'),XDG_CACHE_HOME=str(BASE/'cache'),
               HF_HOME=str(BASE/'hf-cache'),MPLCONFIGDIR=str(BASE/'cache/mpl'))
    with (run/'launch.log').open('a') as log:
        subprocess.run(cmd,cwd=Path(cmd[1]).parents[2],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    for fname in ('training_log.jsonl','feedback.jsonl'):
        rows = [json.loads(line) for line in (run/fname).read_text().splitlines()]
        assert [r['step'] for r in rows] == list(range(1,51))
        if fname.startswith('training'):
            for row in rows:
                for key in ('actor/grad_norm','selfrl/parameter_move_l2','opd/loss_token_mean'):
                    assert math.isfinite(row['data'][key])
                assert row['data']['selfrl/parameter_move_l2'] > 0
    shards = sorted((run/'checkpoints/global_step_50/actor').glob('model_world_size_4_rank_*.pt'))
    assert len(shards) == 4
    (run/'verified.json').write_text(json.dumps(dict(step=50,shards=[str(s) for s in shards])))


if __name__ == '__main__':
    launch(sys.argv[1])
