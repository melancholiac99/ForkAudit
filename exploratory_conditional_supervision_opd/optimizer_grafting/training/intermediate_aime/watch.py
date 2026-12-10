"""Hand results to the research thread when the requested queued jobs finish."""
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import monitor
POWER=HERE.parents[1]/'power_precondition'
AIME=Path('/mnt/data5/ForkAudit/first-generation-aime')
def reason():
    if (AIME/'results.json').is_file():
        return '第一代第10、25步AIME24/25回执已齐，请核验逐题配对、与历史50步两基线比较、归档上传GitHub并交付。'
    for unit, path in [('opd-power32',POWER/'step25.json'),('opd-graft-mid-aime',AIME/'results.json')]:
        if not path.exists() and subprocess.run(['systemctl','--user','is-active','--quiet',unit]).returncode:
            return f'{unit} 队列退出，请检查日志及有效回执后继续。'
    if (POWER/'step25.json').is_file() and not (POWER/'REPORT.md').exists():
        return '两个快照的七组指数预条件冻结结果已齐，请核验32道题的FP32/BF16收益与余弦，按预设规则判读并上传GitHub。'
monitor.HERE=HERE
monitor.reason=reason
monitor.main()
