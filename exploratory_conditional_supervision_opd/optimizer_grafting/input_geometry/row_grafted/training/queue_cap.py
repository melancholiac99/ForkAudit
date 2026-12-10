"""Start Cap-3 when the two GPUs have been released by the Row-Graft evaluation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ['HEAD_TRAINING_ARM']='cap3'
import run

if __name__=='__main__':
    ready=Path('/mnt/data5/ForkAudit/row-graft/formal/task_results.json')
    while not ready.exists():
        time.sleep(15)
    results=json.loads(ready.read_text())
    assert all(results[task]['total']==360 for task in ('aime24','aime25'))
    while True:
        used=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        if len(used.split())==2 and max(map(int,used.split()))<1200:
            break
        time.sleep(15)
    run.main()
