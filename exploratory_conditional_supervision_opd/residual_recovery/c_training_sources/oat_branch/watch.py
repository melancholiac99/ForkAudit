"""Wait for the existing evaluation and sustained idle devices; resume verified stages."""
import os
import subprocess
import sys
import time
from pathlib import Path
here=Path(__file__).resolve().parent
root=Path('/mnt/data4/ForkAudit/oat-branch')
prev=False
while True:
    busy=Path('/proc/58904/cmdline')
    incumbent=busy.exists() and b'sparse_preference/run.py' in busy.read_bytes()
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    idle=[i for i,m,u in (map(int,line.split(',')) for line in gpu.splitlines()) if m<800 and u<5]
    status=f'incumbent={incumbent}, idle={idle}'
    if not (root/'status').exists() or (root/'status').read_text().strip()!=status:
        print(status,flush=True)
    (root/'status').write_text(status+'\n')
    if not incumbent and idle and prev and prev[0]==idle[0] and (here/'READY').exists():break
    prev=idle
    time.sleep(45)
env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(idle[0]),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
(root/'status').write_text(f'running on GPU {idle[0]}\n')
print(f'launch GPU {idle[0]}',flush=True)
proc=subprocess.run([sys.executable,here/'replay.py'],env=env)
if proc.returncode:
    (root/'status').write_text(f'replay exited {proc.returncode}; service retry pending\n')
    raise SystemExit(proc.returncode)
(root/'status').write_text('complete; results.json and responses.npz saved\n')
