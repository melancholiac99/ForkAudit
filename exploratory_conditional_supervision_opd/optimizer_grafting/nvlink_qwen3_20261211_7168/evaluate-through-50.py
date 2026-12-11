import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / 'eval-step10'
BACKEND = Path('/root/data/forkaudit/src/opd-reference-fast/vendor/.build/verl-full')
ENVIRONMENT = Path(sys.executable).parent.parent
ARMS = ('adam', 'graft')
STEPS = (10, 25, 50)
ENV = dict(os.environ, HF_HUB_OFFLINE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
           VLLM_CACHE_ROOT='/root/localstorage/forkaudit/aime-vllm',
           CPATH=f'{ENVIRONMENT}/python-dev/usr/include/python3.12:{ENVIRONMENT}/python-dev/usr/include')


def active_gpus():
    memory = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                                     text=True)
    return [i for i, used in enumerate(memory.splitlines()) if int(used) > 600]


def prepare(step):
    directory = ROOT / f'eval-step{step}'
    directory.mkdir(exist_ok=True)
    for name in ('aime.py', 'grade_aime.py', 'summarize_aime.py', 'aime25.parquet'):
        if directory != TEMPLATE:
            shutil.copyfile(TEMPLATE / name, directory / name)
    for arm in ARMS:
        source = ROOT / f'{arm}-{10 if step == 10 else 50}' / 'checkpoints' / f'global_step_{step}' / 'actor'
        target = directory / arm
        if (target / 'model.safetensors').is_file():
            continue
        with (directory / f'export-{arm}.log').open('a') as log:
            subprocess.run(
                [sys.executable, '-m', 'verl.model_merger', 'merge', '--backend', 'fsdp',
                 '--local_dir', str(source), '--target_dir', str(target)],
                env=dict(ENV, PYTHONPATH=str(BACKEND)), stdout=log, stderr=subprocess.STDOUT, check=True,
            )
    return directory


def evaluate(jobs, diagnostic):
    pending = list(jobs)
    active = {}
    failures = []
    while active or pending:
        for gpu, (process, log, job, attempt) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            log.close()
            del active[gpu]
            directory, arm, lane, start = job
            shard = directory / f'{arm}-{lane}-{start:03}.jsonl.gz'
            print('finished', gpu, job, code, flush=True)
            if not shard.is_file():
                if attempt == 3:
                    failures.append(job)
                else:
                    pending.append((job, attempt + 1))
        for gpu in range(4):
            if gpu in active or not pending or (gpu == 3 and diagnostic.poll() is None):
                continue
            job, attempt = pending.pop(0)
            directory, arm, lane, start = job
            shard = directory / f'{arm}-{lane}-{start:03}.jsonl.gz'
            if shard.is_file():
                pending.insert(0, (job, attempt))
                while pending:
                    (check_dir, check_arm, check_lane, check_start), _ = pending[0]
                    if not (check_dir / f'{check_arm}-{check_lane}-{check_start:03}.jsonl.gz').is_file():
                        break
                    pending.pop(0)
                continue
            log = (directory / f'{arm}-{lane}-{start:03}.log').open('a')
            process = subprocess.Popen([sys.executable, str(directory / 'aime.py'), arm, str(lane), str(start)],
                                       env=dict(ENV, CUDA_VISIBLE_DEVICES=str(gpu)), cwd='/tmp',
                                       stdout=log, stderr=subprocess.STDOUT)
            active[gpu] = process, log, job, attempt
            print('started', gpu, job, attempt, flush=True)
        time.sleep(5)
    if failures:
        raise SystemExit(f'Exhausted three retries for {failures}')


def main():
    while not all((ROOT / f'{arm}-50' / 'completed.json').is_file() for arm in ARMS):
        time.sleep(15)
    while active_gpus():
        time.sleep(5)
    diag = ROOT / 'optimizer-diagnostics'
    with (diag / 'score-checkpoints.log').open('a') as log:
        diagnostic = subprocess.Popen(['bash', str(diag / 'score-checkpoints.sh')],
                                      env=dict(ENV, CUDA_VISIBLE_DEVICES='3'),
                                      stdout=log, stderr=subprocess.STDOUT)
    base = ROOT / 'answer-budget' / 'base-eval'
    for step in STEPS:
        directory = prepare(step)
        jobs = [
            ((directory, arm, lane, start), 1)
            for start in (0, 10, 20) for arm in reversed(ARMS) for lane in (0, 1)
        ]
        if step == 10:
            jobs.extend((((base, 'base', lane, start), 1)
                         for start in (0, 10, 20) for lane in (0, 1)))
        evaluate(jobs, diagnostic)
        with (directory / 'summary.log').open('w') as log:
            subprocess.run([sys.executable, str(directory / 'summarize_aime.py')], env=ENV,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    if diagnostic.wait():
        raise SystemExit("Optimizer fixed-prefix scoring failed. See optimizer-diagnostics/score-checkpoints.log.")


if __name__ == '__main__':
    main()
