"""Yield all GPUs to the already-running supervised training and evaluation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from common import HERE

ROOT=Path('/mnt/data4/ForkAudit/directional-budget')
PRIOR=ROOT.parent/'graft-A'
def status(s):
    path=ROOT/'status.tmp';path.write_text(s+'\n');path.replace(ROOT/'status')
    print(s,flush=True)
def alert(msg):
    sys.path.insert(0,'/mnt/data3/ForkAudit/fork-branched-opd/conditional-feedback')
    from wake_client import Connector
    c=Connector()
    try:
        thread=os.environ['CODEX_THREAD_ID']
        c.request('thread/resume',dict(threadId=thread))
        r=c.request('turn/start',dict(threadId=thread,input=[dict(type='text',text=msg)]))
        assert r['turn']['id']
    finally:c.close()
def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    status('waiting for four idle GPUs' if (PRIOR/'status').exists() and (PRIOR/'status').read_text().startswith('complete:') else 'waiting for existing A graft training, probes and long evaluation')
    while True:
        finished=(PRIOR/'status').exists() and (PRIOR/'status').read_text().startswith('complete:')
        if finished:
            memory=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
            if all(int(x)<600 for x in memory.split()):break
        time.sleep(45)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR=str(ROOT/'mpl'))
    for stage in ('base','A25'):
        if not (HERE/stage/'timing.json').exists():
            status('finite replay '+stage)
            if stage=='A25' and not (ROOT/'native-complete.json').exists():
                subprocess.run([sys.executable,HERE/'native_a25.py'],env=env,check=True)
            subprocess.run([sys.executable,HERE/'replay_phase.py',stage],env=env,check=True)
    subprocess.run([sys.executable,HERE/'budget_results.py'],env=env,check=True)
    status('complete: finite phase 1')
    alert('差异化方向优化阶段一已完成，请核验两个检查点的真实有限步结果、Pareto 图和停止条件，上传 GitHub 并交付。')
if __name__=='__main__':
    try:main()
    except Exception as exc:
        status('failed: '+repr(exc))
        alert('差异化方向优化冻结阶段一失败，请检查 directional-budget 服务日志，从有效回执继续。')
        raise
