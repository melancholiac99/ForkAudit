import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path('/mnt/data5/ForkAudit/long-response')
HIST = Path('/mnt/data4/ForkAudit/graft-A/formal')
BASE = Path('/mnt/data3/ForkAudit/fork-branched-opd/selfrl-opd')
PYTHON = '/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python'
EVAL = '/mnt/data/ForkAudit/math-opsd/conda-env/bin/python'


def replace(path, old, new):
    source = path.read_text()
    assert source.count(old) == 1, (path, old)
    path.write_text(source.replace(old, new))


def train(cap, arm):
    dest = ROOT/str(cap)/arm
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/'completed.json').exists():
        return
    if (dest/'driver.jsonl').exists() and not (dest/'checkpoints/latest_checkpointed_iteration.txt').exists():
        raise RuntimeError(f'Inspect partial run before retry: {dest}')
    backend = dest/'backend'
    shutil.copytree(HIST/'backend', backend, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
    if arm == 'adam':
        replace(backend/'verl/workers/actor/dp_actor.py', 'from graft import optimizer_step\n            optimizer_step(self)', 'from selfrl_diagnostics import optimizer_step\n            optimizer_step(self)')
    else:
        replace(backend/'graft.py', 'MARKS = {1, 5, 10, 25, 50}', 'MARKS = set()')
    trainer = backend/'verl/trainer/ppo/ray_trainer.py'
    anchor = 'metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))'
    replace(trainer, anchor, anchor + """
                lengths = batch.batch['response_mask'].sum(dim=1).detach().cpu().tolist()
                assert len(lengths) == 64
                import json as length_json
                from pathlib import Path as LengthPath
                with (LengthPath(self.config.trainer.default_local_dir).parent/'lengths.jsonl').open('a') as length_log:
                    length_log.write(length_json.dumps(dict(step=self.global_steps, lengths=lengths))+'\\n')""")
    short = Path(f'/tmp/lr{cap}{arm}')
    if not short.exists():
        short.symlink_to(dest)
    assert short.resolve() == dest
    argv = [s.replace('/mnt/data5/ForkAudit/gen2-training/budget',str(dest)).replace('/tmp/g2-budget',str(short)) for s in json.loads((HERE.parent/'gen2_training/argv_budget.json').read_text())]
    options = {'data.max_response_length':cap,'actor_rollout_ref.actor.ppo_max_token_len_per_gpu':cap+1024,
               'trainer.total_training_steps':10, 'trainer.save_freq':5, 'trainer.max_actor_ckpt_to_keep':2}
    for key, value in options.items():
        i, = [i for i,s in enumerate(argv) if s.split('=')[0] == key]
        argv[i] = f'{key}={value}'
    assert f'trainer.default_local_dir={dest}/checkpoints' in argv
    for name in ('tmp','cache','hf'):
        (dest/name).mkdir(exist_ok=True)
    (dest/'argv.json').write_text(json.dumps(argv,indent=2))
    env = dict(os.environ,GRAFT_RUN=str(dest),CUDA_VISIBLE_DEVICES='0,1',HF_HUB_OFFLINE='1',WANDB_MODE='disabled',
               PYTHONPATH=str(backend)+':'+str(Path(argv[1]).parent),VERL_FILE_LOGGER_PATH=str(dest/'driver.jsonl'),
               TMPDIR=str(dest/'tmp'),XDG_CACHE_HOME=str(dest/'cache'),HF_HOME=str(dest/'hf'),OPD_MIN_FREE_GB='0.25')
    with (dest/'launch.log').open('a') as log:
        subprocess.run(argv,env=env,cwd=Path(argv[1]).parents[2],stdout=log,stderr=subprocess.STDOUT,check=True)
    rows = [json.loads(x) for x in (dest/'driver.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows] == list(range(1,11)) and all(math.isfinite(r['data']['actor/grad_norm']) for r in rows)
    assert (dest/'checkpoints/global_step_10/actor/model_world_size_2_rank_1.pt').is_file()
    (dest/'completed.json').write_text('{"steps":10}\n')


if __name__ == '__main__':
    cap = int(sys.argv[1])
    for arm in ('adam','graft'):
        train(cap, arm)
