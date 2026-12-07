import json,math,os,shutil,subprocess,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
VOL=Path('/mnt/data3/ForkAudit/fork-branched-opd')
ROOT=VOL/'a-minus-beta'
ARM='A-minus-beta'
CKPT=Path('/dev/shm/a-minus-beta-50')
BASE=VOL/'selfrl-opd'
PYTHON=HERE.parents[1]/'.runtime/venvs/verl-agent-20bd331b/bin/python'


def launch(stage):
    assert stage in ('smoke','formal')
    run=ROOT/stage
    ref=VOL/'functional-only'/stage
    if (run/'verified.json').exists():return
    if (run/'driver.jsonl').exists() and (run/'driver.jsonl').stat().st_size:
        raise RuntimeError(f'Inspect partial updates at {run} before replay')
    run.mkdir(parents=True,exist_ok=True)
    backend=run/'backend'
    shutil.copytree(ref/'backend',backend,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(HERE/'runtime.py',backend/'compressed_runtime.py')
    driver=backend/'verl/trainer/ppo/ray_trainer.py'
    src=driver.read_text()
    old=f"apply(batch, reward_tensor, self.global_steps, 'D', '{ref}')"
    assert src.count(old)==1
    driver.write_text(src.replace(old,f"apply(batch, reward_tensor, self.global_steps, '{ARM}', '{run}')"))
    link=Path('/tmp')/('amb-'+stage)
    if not link.exists():link.symlink_to(run)
    assert link.resolve()==run
    args=[x.replace(str(ref),str(run)).replace('/tmp/func-'+stage,str(link)).replace('/dev/shm/functional-only-50',str(CKPT))
          for x in json.loads((ref/'argv.json').read_text())]
    (run/'argv.json').write_text(json.dumps(args,indent=2))
    env=dict(os.environ,PYTHONPATH=str(backend)+':'+str(Path(args[1]).parent),HF_HUB_OFFLINE='1',WANDB_MODE='disabled',
             VERL_FILE_LOGGER_PATH=str(run/'driver.jsonl'),OPD_MIN_FREE_GB='8' if stage=='formal' else '0.25',
             TMPDIR=str(BASE/'tmp'),XDG_CACHE_HOME=str(BASE/'cache'),HF_HOME=str(BASE/'hf-cache'))
    with (run/'launch.log').open('a') as log:
        subprocess.run(args,cwd=Path(args[1]).parents[2],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    steps=list(range(1,2 if stage=='smoke' else 51))
    for fname in ('feedback.jsonl','driver.jsonl'):
        rows=[json.loads(x) for x in (run/fname).read_text().splitlines()]
        assert [r['step'] for r in rows]==steps
    for row in rows:
        for key in ('actor/grad_norm','selfrl/parameter_move_l2'):
            assert math.isfinite(row['data'][key]) and row['data'][key]>0
    (run/'verified.json').write_text(json.dumps(dict(steps=len(steps),arm=ARM)))


if __name__=='__main__':
    for stage in ('smoke','formal'):launch(stage)
