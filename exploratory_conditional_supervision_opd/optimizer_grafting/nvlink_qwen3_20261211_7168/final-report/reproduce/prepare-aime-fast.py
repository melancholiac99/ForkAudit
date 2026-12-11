import concurrent.futures
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import time
import sys

ROOT = Path(__file__).resolve().parent
CACHE = Path('/root/localstorage/forkaudit/aime-7168')
BACKEND = Path('/root/data/forkaudit/src/opd-reference-fast/vendor/.build/verl-full')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(task):
    step, arm = task
    ev = ROOT / f'eval-step{step}'
    ev.mkdir(exist_ok=True)
    dst = CACHE / f'step{step}' / arm
    if (dst / '.complete').is_file():
        return
    dst.mkdir(parents=True, exist_ok=True)
    local_model = dst / 'model.safetensors'
    durable = ROOT/'durable-bf16'/f'step{step}'/arm
    if (durable/'.complete').is_file() or step == 10:
        origin = durable if (durable/'.complete').is_file() else ev/arm
        for source in origin.iterdir():
            if source.is_file() and source.name != '.complete':
                shutil.copyfile(source, dst/source.name)
        recorded = origin/'.complete'
        expected = recorded.read_text().strip() if recorded.is_file() else digest(origin/'model.safetensors')
        assert expected == digest(local_model)
    else:
        source = ROOT / f'{arm}-50' / 'checkpoints' / f'global_step_{step}' / 'actor'
        with (ev / f'export-{arm}-nvme.log').open('a') as log:
            env = dict(os.environ, PYTHONPATH=str(BACKEND), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
                       HF_HUB_OFFLINE='1')
            subprocess.run([sys.executable, '-m', 'verl.model_merger', 'merge', '--backend', 'fsdp',
                            '--local_dir', str(source), '--target_dir', str(dst)],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    assert local_model.is_file() and local_model.stat().st_size > 1_000_000_000
    (dst / '.complete').write_text(digest(local_model)+'\n')
    if step != 10 and not os.path.lexists(ev / arm):
        (ev / arm).symlink_to(dst, target_is_directory=True)
    print('ready', step, arm, flush=True)


def main():
    for step in (25, 50):
        ev = ROOT / f'eval-step{step}'
        ev.mkdir(exist_ok=True)
        for name in ('aime.py', 'grade_aime.py', 'summarize_aime.py', 'aime25.parquet'):
            shutil.copyfile(ROOT / 'eval-step10' / name, ev / name)
    recovery_probe = ['pgrep', '-f', f'^python {ROOT}/recover-bf16-cache.py$']
    while subprocess.run(recovery_probe, stdout=subprocess.DEVNULL).returncode == 0:
        time.sleep(5)
    steps = (25, 50) if (ROOT/'eval-step10'/'aime-results.json').is_file() else (10, 25, 50)
    tasks = [(step, arm) for step in steps for arm in ('adam', 'graft')]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(prepare, tasks))


if __name__ == '__main__':
    main()
