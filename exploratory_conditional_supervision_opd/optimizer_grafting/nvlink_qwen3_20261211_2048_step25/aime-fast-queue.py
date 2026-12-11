from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import IO

ROOT = Path(__file__).resolve().parent
NVME = Path('/root/localstorage/forkaudit/aime-2048')
ENVIRONMENT = Path(sys.executable).parent.parent
ENV = dict(os.environ, HF_HUB_OFFLINE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
           VLLM_CACHE_ROOT='/root/localstorage/forkaudit/aime-vllm',
           CPATH=f'{ENVIRONMENT}/python-dev/usr/include/python3.12:{ENVIRONMENT}/python-dev/usr/include')


@dataclass(frozen=True)
class Job:
    step: int | None
    arm: str
    lane: int
    start: int

    @property
    def directory(self):
        return ROOT / f'eval-step{self.step}' if self.step else ROOT / 'answer-budget/base-eval'

    @property
    def model(self):
        return NVME / f'step{self.step}' / self.arm if self.step else self.directory / self.arm

    @property
    def shard(self):
        return self.directory / f'{self.arm}-{self.lane}-{self.start:03}.jsonl.gz'

    def ready(self):
        if self.step is None:
            return self.model.is_dir()
        return (self.model / '.complete').is_file()

    def missing(self):
        return not self.shard.is_file()


@dataclass
class Activity:
    job: Job
    pid: int
    proc: subprocess.Popen | None = None
    log: IO | None = None

    def running(self):
        if self.proc is not None:
            return self.proc.poll() is None
        try:
            state = (Path('/proc') / str(self.pid) / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        except FileNotFoundError:
            return False
        return state not in {'Z', 'X'}


def gpu_memory():
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
                                      '--format=csv,noheader,nounits'], text=True)
    return [int(line) for line in output.splitlines()]


def queue():
    jobs = []
    for step in (25,):
        arms = ('base',) if step is None else ('graft', 'adam')
        for arm in arms:
            jobs.extend(Job(step, arm, lane, offset) for offset in (0, 10, 20) for lane in (0, 1))
    return jobs


def adopt(parent, jobs):
    proc = Path('/proc') / str(parent)
    name = (proc / 'cmdline').read_bytes().split(b'\0')[1]
    assert name == os.fsencode(ROOT / 'evaluate-through-50.py')
    os.kill(parent, signal.SIGSTOP)
    active = {}
    try:
        children = (proc / 'task' / str(parent) / 'children').read_text().split()
        for child in children:
            pid = int(child)
            child_proc = Path('/proc') / child
            argv = os.fsdecode((child_proc/'cmdline').read_bytes()).split('\0')
            if len(argv) < 6:
                continue
            job = next((j for j in jobs if str(j.directory/'aime.py') == argv[1] and
                        (j.arm, str(j.lane), str(j.start)) == tuple(argv[2:5])), None)
            assert job is not None, f'Unexpected in-flight subprocess {pid}'
            cvd = next(line for line in (child_proc/'environ').read_bytes().split(b'\0')
                       if line.startswith(b'CUDA_VISIBLE_DEVICES='))
            gpu = int(cvd.split(b'=', 1)[1])
            assert gpu not in active
            active[gpu] = Activity(job, pid)
            print('adopted', gpu, pid, job, flush=True)
    except BaseException:
        os.kill(parent, signal.SIGCONT)
        raise
    return active


def launch(gpu, job, attempt):
    log = job.shard.with_suffix('.fast.log').open('a')
    proc = subprocess.Popen([sys.executable, str(job.directory/'aime.py'),
                             job.arm, str(job.lane), str(job.start)],
                            cwd='/tmp', env=dict(ENV, CUDA_VISIBLE_DEVICES=str(gpu),
                                                 FORKAUDIT_EVAL_MODEL=str(job.model)),
                            stdout=log, stderr=subprocess.STDOUT)
    print('started', gpu, proc.pid, attempt, job, flush=True)
    return Activity(job, proc.pid, proc, log)


def summarize_ready(jobs):
    for step in (25,):
        tasks = [job for job in jobs if job.step == step]
        directory = tasks[0].directory
        if not (directory/'aime-results.json').is_file() and not any(job.missing() for job in tasks):
            with (directory/'summary.log').open('a') as log:
                subprocess.run([sys.executable, str(directory/'summarize_aime.py')],
                               env=ENV, stdout=log, stderr=subprocess.STDOUT, check=True)
            print('AIME summary ready', step, flush=True)


def run(parent):
    jobs = queue()
    active = adopt(parent, jobs) if parent else {}
    attempts = {}
    parent_stopped = parent is not None
    try:
        while True:
            for gpu, work in list(active.items()):
                if work.running():
                    continue
                if work.log:
                    work.log.close()
                del active[gpu]
                print('finished', gpu, work.pid, not work.job.missing(), work.job, flush=True)
            if parent_stopped and all(work.proc is not None for work in active.values()):
                os.kill(parent, signal.SIGKILL)
                parent_stopped = False
            summarize_ready(jobs)
            remaining = [job for job in jobs if job.missing()]
            if not remaining and not active:
                return
            assigned = {activity.job for activity in active.values()}
            available = [job for job in remaining if job not in assigned and attempts.get(job, 0) < 3]
            if not available and not active and remaining:
                raise RuntimeError(f'Evaluation exhausted retries: {remaining}')
            for gpu, used in enumerate(gpu_memory()):
                if gpu in active or used > 600:
                    continue
                job = next((job for job in available if job.ready()), None)
                if job is None:
                    continue
                available.remove(job)
                attempts[job] = attempts.get(job, 0) + 1
                active[gpu] = launch(gpu, job, attempts[job])
            time.sleep(5)
    finally:
        if parent_stopped:
            os.kill(parent, signal.SIGCONT)


if __name__ == '__main__':
    with (ROOT / 'aime-queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(int(sys.argv[1]) if len(sys.argv) > 1 else None)
