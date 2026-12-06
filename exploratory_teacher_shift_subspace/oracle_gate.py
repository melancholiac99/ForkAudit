import json
import os
import subprocess
import sys
from pathlib import Path
d=Path(__file__).resolve().parent
def recovery(g,source):
    a=b=0
    for f in (0,1):
        data=json.loads((d/f'eval_{g}_{f}.json').read_text())
        a+=sum(data[f'delta_{source}:64'])
        b+=sum(data['base'])
    return 1-a/b
if min(recovery('Math','WildChat'),recovery('WildChat','Math'))<.50:
    jobs=[subprocess.Popen([sys.executable,str(d/'oracle.py'),g,str(f)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),OMP_NUM_THREADS='1')) for i,(g,f) in enumerate([(g,f) for g in ('Math','WildChat') for f in (0,1)])]
    assert [j.wait() for j in jobs]==[0]*4
