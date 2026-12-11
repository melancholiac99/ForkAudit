from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import IO

ROOT = Path(__file__).resolve().parent
GRAFT = ROOT.parent / 'qwen3-grafting-gen1-nvlink-2048-graft50'
NVME = Path('/root/localstorage/forkaudit/aime-2048-momentum')
ENVIRONMENT = Path(sys.executable).parent.parent
ENV = dict(os.environ, HF_HUB_OFFLINE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
           VLLM_CACHE_ROOT='/root/localstorage/forkaudit/aime-vllm',
           CPATH=f'{ENVIRONMENT}/python-dev/usr/include/python3.12:{ENVIRONMENT}/python-dev/usr/include')


@dataclass(frozen=True)
class Job:
    step: int
    arm: str
    lane: int
    start: int

    @property
    def directory(self):
        return (GRAFT if self.arm == 'graft' else ROOT) / f'eval-step{self.step}'

    @property
    def model(self):
        if self.arm == 'graft':
            return Path('/root/localstorage/forkaudit/aime-2048/step50/graft')
        return NVME / f'step{self.step}' / self.arm

    @property
    def shard(self):
        return self.directory / f'{self.arm}-{self.lane}-{self.start:03}.jsonl.gz'

    def ready(self):
        return (self.model / '.complete').is_file()

    def missing(self):
        return not self.shard.is_file()


@dataclass
class Activity:
    job: Job
    proc: subprocess.Popen
    log: IO


def gpu_memory():
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
                                      '--format=csv,noheader,nounits'], text=True)
    return [int(line) for line in output.splitlines()]


def queue():
    # Start the longest known group as soon as its weights arrive.
    groups = [(50, 'graft')] if os.environ.get('FORKAUDIT_EVAL_GRAFT50') == '1' else []
    groups.extend((step, 'momentum') for step in (10, 25, 50))
    return [Job(step, arm, lane, offset) for step, arm in groups
            for offset in (0, 10, 20) for lane in (0, 1)]


def launch(gpu, job, attempt):
    log = job.shard.with_suffix('.fast.log').open('a')
    proc = subprocess.Popen([sys.executable, str(job.directory/'aime.py'),
                             job.arm, str(job.lane), str(job.start)],
                            cwd='/tmp', env=dict(ENV, CUDA_VISIBLE_DEVICES=str(gpu),
                                                 FORKAUDIT_EVAL_MODEL=str(job.model),
                                                 FORKAUDIT_EVAL_GPU_MEMORY='.95' if attempt == 1 else '.91'),
                            stdout=log, stderr=subprocess.STDOUT)
    print('started', gpu, proc.pid, attempt, job, flush=True)
    return Activity(job, proc, log)


def summarize_ready(jobs):
    for arm, step in dict.fromkeys((job.arm, job.step) for job in jobs):
        tasks = [job for job in jobs if (job.arm, job.step) == (arm, step)]
        directory = tasks[0].directory
        if not (directory/'aime-results.json').is_file() and not any(job.missing() for job in tasks):
            with (directory/'summary.log').open('a') as log:
                subprocess.run([sys.executable, str(ROOT/'summarize-aime-panel.py'), str(directory), arm],
                               env=ENV, stdout=log, stderr=subprocess.STDOUT, check=True)
            print('AIME summary ready', arm, step, flush=True)


def run():
    jobs = queue()
    active = {}
    attempts = {}
    while True:
        for gpu, work in list(active.items()):
            if work.proc.poll() is None:
                continue
            work.log.close()
            del active[gpu]
            print('finished', gpu, work.proc.pid, not work.job.missing(), work.job, flush=True)
        summarize_ready(jobs)
        remaining = [job for job in jobs if job.missing()]
        if not remaining and not active:
            return
        assigned = {activity.job for activity in active.values()}
        available = [job for job in remaining if job not in assigned and attempts.get(job, 0) < 3]
        if not available and not active and remaining:
            raise RuntimeError(f'Evaluation exhausted retries: {remaining}')
        if available and not active and not any(job.ready() for job in available):
            running = any(subprocess.run(['pgrep', '-f', pattern], stdout=subprocess.DEVNULL).returncode == 0
                          for pattern in (f'^bash {GRAFT}/run-graft50.sh( |$)',
                                          f'^bash {ROOT}/prepare-exports.sh( |$)'))
            if not running:
                raise RuntimeError(f'Missing evaluation exports: {available}')
        for gpu, used in enumerate(gpu_memory()):
            if gpu in active or used > 600 or (gpu == 0 and (ROOT/'fixed-prefix-reserved').exists()):
                continue
            job = next((job for job in available if job.ready()), None)
            if job is None:
                continue
            available.remove(job)
            attempts[job] = attempts.get(job, 0) + 1
            active[gpu] = launch(gpu, job, attempts[job])
        time.sleep(5)


if __name__ == '__main__':
    with (ROOT / 'aime-queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run()
