"""Run the five diagnostic receipts after directional replay; wake the research thread."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
BUDGET=HERE.parents[1]/'directional_budget'
sys.path.insert(0,str(BUDGET))
from wait_for_gpus import alert
WORK=Path('/mnt/data4/ForkAudit/directional-budget')
STATUS=WORK/'fusion-status'

def mark(message):
    temp=STATUS.with_suffix('.tmp')
    temp.write_text(message+'\n')
    temp.replace(STATUS)
    print(message,flush=True)

def run():
    mark('waiting for directional budget completion')
    while not ((BUDGET/'results.json').exists() and (BUDGET/'REPORT.md').exists() and (WORK/'status').read_text().startswith('complete:')):
        time.sleep(30)
    assert all((BUDGET/s/'timing.json').exists() for s in ('base','A25'))
    # Only reclaim the six reproducible transfer buffers on our private memory mount.
    cache=WORK/'native-memory'
    if cache.is_mount():
        for arm in ('A0','A1','F0','F1','R0','R1'):
            for rank in range(4):
                (cache/f'{arm}-rank{rank}.pt').unlink(missing_ok=True)
    for step in (25,1,5,10,50):
        receipt=HERE/f'step{step}.json'
        if receipt.exists():
            saved=json.loads(receipt.read_text())
            assert saved['step']==step and all(len(a['finite'])==32 for a in saved['arms'].values()) and len(saved['arms'])==5
            continue
        mark(f'waiting for one free GPU for step {step}')
        while True:
            usage=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
            idle=[int(i) for i,m in (line.split(',') for line in usage.splitlines()) if int(m)<600]
            mem=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))
            if idle and mem>46*1024*1024:break
            time.sleep(30)
        mark(f'fusion step {step} on GPU {idle[0]}')
        subprocess.run([sys.executable,HERE/'experiment.py',str(step)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(idle[0]),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),check=True)
    subprocess.run([sys.executable,HERE/'experiment.py','report'],check=True)
    mark('complete: five fusion receipts')
    alert('五个检查点的方向融合冻结诊断已完成。请核验、将全部实验归档并核对其他会话和实例身份，按授权办理智星云退租并核验回执。')
if __name__=='__main__':
    try:run()
    except Exception as exc:
        mark('failed: '+repr(exc))
        alert('方向融合冻结服务退出，请核对有效回执，修复并继续。')
        raise
