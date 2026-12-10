"""Notify the research thread on verified evaluation or a stopped pipeline."""
import sys
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path('/mnt/data5/ForkAudit/row-graft/formal')
sys.path.insert(0,str(HERE.parents[2]/'training'))
import monitor


def reason():
    if (ROOT/'task_results.json').is_file():
        return 'Row-Graft 50步与 AIME24/25 长评测已完成，请核验逐题结果，与第一代、1.5代和 Full Gram 配对比较，归档并上传 GitHub。'
    if subprocess.run(['systemctl','--user','is-active','--quiet','opd-rowgraft-50']).returncode:
        return 'Row-Graft 训练或评测服务退出，请检查日志、保留有效结果并继续。'


monitor.HERE = HERE
monitor.reason = reason
monitor.main()
