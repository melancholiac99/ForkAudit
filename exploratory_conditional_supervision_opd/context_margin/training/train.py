"""Prepare an isolated historical backend; execute only with --execute."""
import argparse
import json
import os
import subprocess
import hashlib
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parents[1]/'sparse_preference'))
import runtime_common as rt


def prepare(arm,stage,root):
    source = rt.VOL/'functional-only'/stage
    run = root/f'cm-{arm}-{stage}'
    vendor = run/'backend'
    run.mkdir(parents=True,exist_ok=True)
    shutil.copytree(source/'backend',vendor,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    short = Path('/tmp')/('cm-'+hashlib.sha256(str(run).encode()).hexdigest()[:12])
    if not short.exists():
        short.symlink_to(run)
    assert short.resolve()==run.resolve()
    cmd = [s.replace(str(source),str(run)).replace(f'/tmp/func-{stage}/',str(short)+'/')
           for s in json.loads((source/'argv.json').read_text())]
    driver = vendor/'verl/trainer/ppo/ray_trainer.py'
    src = driver.read_text()
    start = src.index('                            from compressed_runtime import apply')
    end = src.index('                            reward_extra_infos_dict',start)
    replacement = f'                            from margin_channel import apply\n                            reward_tensor, diagnostics = apply(batch, self.global_steps, {arm!r})\n                            metrics.update(diagnostics)\n'
    src = src[:start]+replacement+src[end:]
    compile(src,str(driver),'exec')
    driver.write_text(src)
    shutil.copyfile(HERE/'channel.py',vendor/'margin_channel.py')
    cmd = [f'trainer.default_local_dir={run}/checkpoints' if s.startswith('trainer.default_local_dir=') else s for s in cmd]
    rt.save(run/'argv.json',cmd)
    return run,vendor,cmd


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=('Mean','Difference'))
    p.add_argument('stage',choices=('smoke','formal'))
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    runpath=args.root.resolve()/f'cm-{args.arm}-{args.stage}'
    if (runpath/'driver.jsonl').exists() or (runpath/'checkpoints').exists():
        raise FileExistsError(runpath)
    run,vendor,cmd=prepare(args.arm,args.stage,args.root.resolve())
    if args.execute:
        from panel import audit_split
        audit_split()
        if args.stage=='formal':
            smoke=json.loads((args.root/f'cm-{args.arm}-smoke/verified.json').read_text())
            assert smoke==dict(arm=args.arm,steps=1)
        scratch = run/'tmp'
        scratch.mkdir(exist_ok=True)
        cache = run/'cache'
        cache.mkdir(exist_ok=True)
        env = dict(os.environ, PYTHONPATH=str(vendor)+os.pathsep+str(Path(cmd[1]).parent),
                   VERL_FILE_LOGGER_PATH=str(run/'driver.jsonl'), HF_HUB_OFFLINE='1',
                   TMPDIR=str(scratch), XDG_CACHE_HOME=str(cache), MPLCONFIGDIR=str(cache/'mpl'),
                   HF_HOME=str(cache/'hf'), WANDB_MODE='disabled', OPD_MIN_FREE_GB='0.25')
        with (run/'launch.log').open('a') as log:
            subprocess.run(cmd,cwd=Path(cmd[1]).parents[2],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        rows=[json.loads(s) for s in (run/'driver.jsonl').read_text().splitlines()]
        steps=1 if args.stage=='smoke' else 50
        assert [r['step'] for r in rows]==list(range(1,steps+1))
        assert all(r['data']['margin/pairs']>0 for r in rows)
        rt.save(run/'verified.json',dict(arm=args.arm,steps=steps))
