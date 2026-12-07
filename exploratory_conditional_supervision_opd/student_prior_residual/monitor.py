"""Notify the current research thread on a stall, failed stage or final receipt."""
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = Path('/mnt/data3/ForkAudit/fork-branched-opd/student-prior-residual')
sys.path.insert(0,str(ROOT.parent/'conditional-feedback'))
from wake_client import Connector


def active(name):
    return subprocess.run(['systemctl','is-active','--quiet',name]).returncode == 0


def status():
    if (HERE/'training_results.json').exists() and not active('student-residual-eval'):
        return '两组训练及长评测已结束，请核验提交归档、交付后按此前授权关机退租。'
    training = active('student-residual-50')
    if not training and not all((ROOT/a/'formal/verified.json').exists() for a in ('I-Anchor','Residual')):
        return '训练服务已退出，缺少完整的50步回执。请修复并继续。'
    if not training and not active('student-residual-eval'):
        return '评测服务已退出，缺少最终报告。请从有效分片继续。'
    paths = list(ROOT.glob('*/formal/launch.log')) if training else list(ROOT.glob('eval-*.log'))
    paths += list(ROOT.glob('*/formal/feedback.jsonl') if training else ROOT.glob('evaluation/*/*/*.receipt.json'))
    if paths and time.time()-max(p.stat().st_mtime for p in paths) > (600 if training else 2700):
        return '服务长时间没有进度，请检查四卡、磁盘及最新日志，修复后继续。'


if __name__ == '__main__':
    notified = None
    while True:
        msg = status()
        if msg and msg != notified:
            conn = Connector()
            thread = os.environ['CODEX_THREAD_ID']
            conn.request('thread/resume',dict(threadId=thread))
            receipt = conn.request('turn/start',dict(threadId=thread,input=[dict(type='text',text='Student-Prior Residual OPD：'+msg)]))
            assert receipt['turn']['id']
            conn.close()
            notified = msg
            if (HERE/'training_results.json').exists():
                break
        if not msg: notified = None
        time.sleep(45)
