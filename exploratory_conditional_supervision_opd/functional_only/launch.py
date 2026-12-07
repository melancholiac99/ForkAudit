import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
VOL=Path('/mnt/data3/ForkAudit/fork-branched-opd')
BASE=VOL/'selfrl-opd'
ROOT=VOL/'functional-only'


def launch(stage):
    frozen=stage in ('base','A25')
    assert frozen or stage in ('smoke','formal')
    source=VOL/'basis-bias'/stage if frozen else VOL/'conditional-supervision/D'/stage
    run=ROOT/stage
    run.mkdir(parents=True,exist_ok=True)
    receipt=run/'verified.json'
    if receipt.exists():
        return
    backend=run/'backend'
    shutil.copytree(source/'backend',backend,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    driver=backend/'verl/trainer/ppo/ray_trainer.py'
    for path in ([driver,backend/'verl/workers/actor/dp_actor.py'] if frozen else [driver]):
        text=path.read_text()
        assert str(source) in text
        path.write_text(text.replace(str(source),str(run)))
    shutil.copy2(HERE/'functional.py',backend)
    if frozen:
        for name in ('diagnostic.py','frozen_local.py'):
            shutil.copy2(HERE/name,backend)
        for name in ('expected_batch.json','reference.json'):
            shutil.copy2(source/name,run/name)
    else:
        shutil.copy2(HERE/'functional.py',backend/'compressed_runtime.py')
    short=Path('/tmp')/('func-'+stage)
    if not short.exists():
        short.symlink_to(run)
    assert short.resolve()==run
    cmd=json.loads((source/'argv.json').read_text())
    cmd=[x.replace(str(source),str(run)) for x in cmd]
    for i,x in enumerate(cmd):
        if 'ray_init._temp_dir=' in x:
            cmd[i]='+ray_kwargs.ray_init._temp_dir='+str(short/'ray')
        if x.startswith('trainer.default_local_dir=') and stage=='formal':
            cmd[i]='trainer.default_local_dir=/dev/shm/functional-only-50'
        if x=='trainer.save_freq=25' and stage=='formal':
            cmd[i]='trainer.save_freq=50'
    if stage=='formal':
        cmd.append('actor_rollout_ref.actor.checkpoint.save_contents=[model]')
    (run/'argv.json').write_text(json.dumps(cmd,indent=2))
    env=dict(os.environ,PYTHONPATH=str(backend)+os.pathsep+str(Path(cmd[1]).parent),
             HF_HUB_OFFLINE='1',WANDB_MODE='disabled',OPD_MIN_FREE_GB='0.25' if stage!='formal' else '8',
             VERL_FILE_LOGGER_PATH=str(run/'driver.jsonl'),TMPDIR=str(BASE/'tmp'),
             XDG_CACHE_HOME=str(BASE/'cache'),HF_HOME=str(BASE/'hf-cache'),MPLCONFIGDIR=str(BASE/'cache/mpl'))
    with (run/'launch.log').open('a') as log:
        subprocess.run(cmd,cwd=Path(cmd[1]).parents[2],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    if frozen:
        for name in ('local','gradient','batch'):
            json.loads((run/(name+'.json')).read_text())
    else:
        import math
        rows=[json.loads(l) for l in (run/'driver.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rows]==list(range(1,(51 if stage=='formal' else 2)))
        for row in rows:
            for key in ('actor/grad_norm','selfrl/parameter_move_l2'):
                v=row['data'][key]
                assert math.isfinite(v) and v>0
    receipt.write_text(json.dumps(dict(stage=stage,complete=True)))


if __name__=='__main__':
    for stage in sys.argv[1:]:
        launch(stage)
