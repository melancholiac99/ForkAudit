"""Wake the authorized research thread on a failed service, stalled progress, or completed archive."""

import subprocess
import sys
import time

from train import HERE, ROOT

sys.path.insert(0, str(HERE.parent / "training"))
import monitor


def active(name):
    return subprocess.run(["systemctl", "--user", "is-active", "--quiet", name]).returncode == 0


def reason():
    if (HERE / "REPORT.md").exists() and (HERE / "training_verification.json").exists():
        return "R1 轻量版50步和第10、25、50步AIME评测已完成。请核验第25步主指标、配对区间与每步训练记录，归档并上传 GitHub。"
    if active("opd-r1gd-train"):
        state = ROOT / "driver.jsonl"
        timeout = 900
    elif active("opd-r1gd-eval"):
        files = [ROOT / "driver.jsonl", *ROOT.glob("*-aime*-*.log")]
        state = max((p for p in files if p.is_file()), key=lambda p: p.stat().st_mtime)
        timeout = 2100
    else:
        return "R1 轻量版训练或 AIME 服务退出。请查看 opd-r1gd-train、opd-r1gd-eval 和最近有效检查点或评测回执，修复并继续。"
    if state.exists() and time.time() - state.stat().st_mtime > timeout:
        return "R1 轻量版服务长时间没有新进度。请检查训练与 AIME 日志、显卡和磁盘，并从有效阶段继续。"


if __name__ == "__main__":
    monitor.reason = reason
    monitor.HERE = HERE
    monitor.main()
