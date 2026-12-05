"""Start subsequent evaluation cells as soon as this GPU's current shard exits."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from evaluate import BASE, HERE, ROOT, TASKS, digest
import json


def run(lane, incumbent):
    # The running worker predates the device lock. Wait for its process group
    # to exit before launching new work on this device.
    while Path(f'/proc/{incumbent}').exists():
        time.sleep(2)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(lane), HF_HUB_OFFLINE='1',
               TMPDIR=str(BASE/'tmp'), XDG_CACHE_HOME=str(BASE/'cache'),
               PYTHONPATH=str(HERE.parent/'exploratory_selfrl_opd'))
    for task in TASKS:
        for state in ('B0', 'short50'):
            rows = ROOT/'evaluation'/state/task/f'{lane}.jsonl.gz'
            receipt = rows.with_suffix('.receipt.json')
            if receipt.exists() and digest(rows) == json.loads(receipt.read_text())['sha256']:
                continue
            with (ROOT/f'eval-{state}-{task}-{lane}.log').open('a') as log:
                worker = subprocess.Popen([sys.executable, str(HERE/'evaluate.py'), state,
                                           task, str(lane)], env=env, stdout=log,
                                          stderr=subprocess.STDOUT, start_new_session=True)
                verified = None
                while worker.poll() is None:
                    if verified is None and receipt.exists() and receipt.stat().st_size:
                        if digest(rows) != json.loads(receipt.read_text())['sha256']:
                            raise RuntimeError(f'Invalid digest: {rows}')
                        verified = time.monotonic()
                    if verified is not None and time.monotonic() - verified > 20:
                        try:
                            os.killpg(worker.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        break
                    time.sleep(2)
                code = worker.wait()
                if code and not (verified is not None and code == -signal.SIGKILL):
                    raise RuntimeError((state, task, lane, code))


if __name__ == '__main__':
    run(int(sys.argv[1]), int(sys.argv[2]))
