"""Resume the authorized research session on a persistent failure or stalled job."""
import json
import os
import subprocess
import time
from pathlib import Path

WORK = Path('/mnt/data3/ForkAudit/fork-branched-opd/clip-weight-target')
THREAD = os.environ['CODEX_THREAD_ID']
units = ['forkaudit-clip-weight-target-' + s for s in ('train', 'finish')]
previous = {}
while not (WORK / 'release-accepted.json').exists():
    for unit in units:
        if unit.endswith('train') and (WORK / 'R-TargetOnly/trained.json').exists():
            continue
        raw = subprocess.check_output(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'NRestarts'], text=True)
        state = dict(line.split('=', 1) for line in raw.splitlines())
        attempt = int(state['NRestarts'])
        active = state['ActiveState']
        paths = list(WORK.glob('R-*/train.log')) + list(WORK.glob('post-*.log'))
        if unit.endswith('finish') and (WORK/'R-TargetOnly/trained.json').exists():
            paths += [p for p in WORK.rglob('*') if p.is_file() and ('eval' in str(p) or p.name.startswith('audit-'))]
        age = time.time() - max((p.stat().st_mtime for p in paths if p.exists()),default=time.time())
        signature = (attempt,active,age > 1800)
        if (attempt or active in ('inactive','failed') or age > 1800) and previous.get(unit) != signature:
            previous[unit] = signature
            prompt = f'自动监控发现 clip_weight_target 的 {unit} 状态 {active}、重启次数 {attempt}、最近日志 {age/60:.0f} 分钟前。请核对实际进度，修复故障、续跑当前登记任务，核验上传后按原指令保盘退租。'
            result = subprocess.run(['/root/.local/bin/codex','exec','resume',THREAD,prompt],cwd='/root/ForkAudit')
            if result.returncode:
                previous.pop(unit,None)
        else:
            previous[unit] = signature
    time.sleep(60)
