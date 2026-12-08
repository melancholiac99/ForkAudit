import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
VOL = Path('/mnt/data3/ForkAudit/fork-branched-opd')
BASE = VOL / 'selfrl-opd'
ROOT = Path(os.environ.get('SPARSE_OPD_ROOT', '/tmp/sparse-opd-v1'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Historical source mismatch at {old!r}')
    return source.replace(old, new)


def prepare(stage, tag):
    source = VOL / 'functional-only' / stage
    run = ROOT / tag
    run.mkdir(parents=True, exist_ok=True)
    vendor = run / 'backend'
    shutil.copytree(source / 'backend', vendor, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__'))
    cmd = json.loads((source / 'argv.json').read_text())
    short = Path('/tmp') / ('s1-' + tag)
    if not short.exists():
        short.symlink_to(run)
    assert short.resolve() == run.resolve()
    cmd = [x.replace(str(source), str(run)).replace(f'/tmp/func-{stage}/', str(short) + '/') for x in cmd]
    return run, vendor, cmd


def execute(run, vendor, cmd):
    save(run / 'argv.json', cmd)
    env = dict(os.environ, PYTHONPATH=str(vendor) + os.pathsep + str(Path(cmd[1]).parent),
               HF_HUB_OFFLINE='1', WANDB_MODE='disabled', OPD_MIN_FREE_GB='0.25',
               VERL_FILE_LOGGER_PATH=str(run / 'driver.jsonl'), TMPDIR=str(BASE / 'tmp'),
               XDG_CACHE_HOME=str(BASE / 'cache'), HF_HOME=str(BASE / 'hf-cache'),
               MPLCONFIGDIR=str(BASE / 'cache/mpl'))
    with (run / 'launch.log').open('a') as log:
        subprocess.run(cmd, cwd=Path(cmd[1]).parents[2], env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
