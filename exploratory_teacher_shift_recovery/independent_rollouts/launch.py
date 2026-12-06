import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(__file__).resolve().parent
def worker(gpu, groups):
    for g in groups:
        subprocess.run([sys.executable, str(root / 'run.py'), sys.argv[1], g],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1'), check=True)
with ThreadPoolExecutor(4) as pool:
    jobs = [pool.submit(worker, i, gs) for i, gs in enumerate([['Empty-original','Self'],['WildChat'],['Simple'],['Code']])]
    for job in jobs:
        job.result()
