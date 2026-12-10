"""Reuse the experiment thread notifier for the two sequential jobs."""
import importlib.util
import subprocess
import time
from train import HERE, ROOT

spec=importlib.util.spec_from_file_location('existing_monitor',HERE.parent/'training/monitor.py')
monitor=importlib.util.module_from_spec(spec)
spec.loader.exec_module(monitor)


def reason():
    if (HERE/'results.json').is_file():
        return '第二代 Grafting 双卡两组训练及长评测已结束，请核验配对结果并上传 GitHub。'
    training=not (ROOT/'fixed/completed.json').exists()
    unit='opd-gen2-online' if training else 'opd-gen2-evaluate'
    if subprocess.run(['systemctl','--user','is-active','--quiet',unit]).returncode:
        return f'第二代 Grafting {unit} 服务退出，请核查并从有效检查点继续。'
    files=list(ROOT.glob('*/launch.log')) if training else list(ROOT.glob('*/eval-*.log'))
    if files and time.time()-max(p.stat().st_mtime for p in files)>3600:
        return f'第二代 Grafting {unit} 一小时没有日志进展，请核查。'

    for panel in ('aime24-aime25','aime24'):
        if (ROOT/f'early-{panel}-results.json').exists():
            return f'第二代 Grafting {panel} 两组完整逐题评测已核验，请交付阶段成绩并继续剩余评测。'

monitor.reason=reason
monitor.main()
