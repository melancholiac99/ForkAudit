"""Notify the research thread on verified evaluation or a stopped pipeline."""
import os
import sys
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARM=os.environ.get('HEAD_TRAINING_ARM','row-graft')
ROOT=Path('/mnt/data5/ForkAudit')/ARM/'formal'
UNIT='opd-cap3-50' if ARM=='cap3' else 'opd-rowgraft-50'
sys.path.insert(0,str(HERE.parents[2]/'training'))
import monitor


def reason():
    if (ROOT/'task_results.json').is_file():
        return f'{ARM} 50步与 AIME24/25 长评测已完成，请核验逐题结果，与第一代、1.5代和 Full Gram 配对比较，归档并上传 GitHub。'
    if subprocess.run(['systemctl','--user','is-active','--quiet',UNIT]).returncode:
        return f'{ARM} 训练或评测服务退出，请检查日志、保留有效结果并继续。'


monitor.HERE = HERE
monitor.reason = reason
monitor.main()
