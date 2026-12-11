"""Notify the requesting research thread when the pilot finishes or needs attention."""
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'training'))
import monitor

def reason():
    root=Path('/mnt/data5/ForkAudit/long-response')
    if (root/'complete.json').exists():
        return '双卡长轨迹 AdamW/Grafting 10 步、分段留出收益和 AIME 长评测已齐，请核验归档并交付。'
    if subprocess.run(['systemctl','--user','is-active','--quiet','opd-long-response-finish']).returncode:
        return '双卡长轨迹实验服务退出，请检查训练、留出收益与评测回执并从有效阶段继续。'
    # A training process can remain alive even when it stops producing updates.
    for cap in (8192,4096):
        for arm in ('adam','graft'):
            run=root/str(cap)/arm
            if not (run/'launch.log').exists() or (run/'completed.json').exists():
                continue
            if cap==8192 and (root/'4096').exists():
                continue
            files=[run/name for name in ('launch.log','driver.jsonl','lengths.jsonl')]
            latest=max(p.stat().st_mtime for p in files if p.exists())
            if time.time()-latest>1800:
                return f'长轨迹 {arm} 上限 {cap} 训练日志已 30 分钟无更新，请检查 GPU 与最新步骤。'

monitor.reason=reason
monitor.HERE=HERE
monitor.main()
