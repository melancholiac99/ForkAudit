from pathlib import Path
import importlib.util
import subprocess
import time

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('existing_monitor',HERE.parent/'training/monitor.py')
import sys
sys.path.insert(0,str(HERE.parent/'training'))
monitor=importlib.util.module_from_spec(spec)
spec.loader.exec_module(monitor)
monitor.HERE=HERE
def reason():
    if (HERE/'REPORT.md').exists() and (HERE/'results.json').exists():
        return '输出头输入几何 CPU 冻结实验已完成，请核验等实际 KL、误差放大与配对区间，上传 GitHub 并交付。'
    if subprocess.run(['systemctl','--user','is-active','--quiet','opd-input-geometry-score']).returncode:
        return '输出头输入几何冻结回放服务退出，请检查日志和有效回执，修复后继续。'
    return None
monitor.reason=reason
monitor.main()
