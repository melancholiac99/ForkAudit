import subprocess
import sys
from pathlib import Path

from run import HERE, STATUS

sys.path.insert(0,str(HERE.parents[1]/'training'))
import monitor


def reason():
    status=STATUS.read_text() if STATUS.exists() else 'starting'
    if status=='complete':
        return '长轨迹双卡 AdamW/Grafting 各50步及25/50步 AIME 已完成，核验逐题结果并归档上传。'
    if subprocess.run(['systemctl','--user','is-active','--quiet','opd-long-paired50']).returncode:
        return f'长轨迹双卡50步任务退出（{status}），请检查有效快照及回执并继续。'


monitor.reason=reason
monitor.HERE=HERE
monitor.main()
