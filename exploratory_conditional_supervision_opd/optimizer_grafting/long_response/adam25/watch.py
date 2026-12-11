"""Wake the research session to verify final receipts or recover a failed service."""
import subprocess
import sys
from pathlib import Path

from run import dest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'training'))
import monitor


def reason():
    if (dest/'completed.json').exists():
        return '长轨迹 AdamW 25步及15/20/25步 AIME 回执已齐，核验重跑前10步、逐题配对追平结果，归档上传 GitHub。'
    if subprocess.run(['systemctl','--user','is-active','--quiet','opd-long-adam25']).returncode:
        return '长轨迹 AdamW 25步服务退出，请检查最近检查点、训练日志及 AIME 回执并继续。'


monitor.reason=reason
monitor.HERE=Path(__file__).resolve().parent
monitor.main()
