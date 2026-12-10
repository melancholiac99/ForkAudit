"""Reuse the existing experiment notifier for completion and recoverable failures."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/data5/ForkAudit/head-full-gram/formal')
sys.path.insert(0,str(HERE.parents[1]/'training'))
spec=importlib.util.spec_from_file_location('monitor',HERE.parents[1]/'training/monitor.py')
monitor=importlib.util.module_from_spec(spec)
spec.loader.exec_module(monitor)
monitor.HERE=HERE


def reason():
    if (ROOT/'eval_complete.json').exists() and (ROOT/'curve-50.json').exists():
        return 'Full Gram 自身 on-policy 50步及四检查点累计曲线、长评测已完成，请核验、比较第一代和融合基线，上传 GitHub 并交付。'
    for name, receipt in [('trajectory','completed.json'),('curve','curve-50.json'),('eval','eval_complete.json')]:
        if not (ROOT/receipt).exists():
            status=subprocess.run(['systemctl','--user','show','-p','NRestarts','--value',f'opd-fullgram-own-{name}'],capture_output=True,text=True)
            if status.stdout.strip().isdigit() and int(status.stdout)>0:
                return f'Full Gram {name} 服务有重试，请检查日志、已有回执及资源，从有效检查点继续。'
    for step in (26, 11, 6):
        if (ROOT/f'temporal-{step}.json').exists():
            return f'Full Gram 自身轨迹第 {step} 步的时间聚合机制回放已完成，请核验配对区间，上传 GitHub 并交付。'
    return None


monitor.reason=reason
monitor.main()
