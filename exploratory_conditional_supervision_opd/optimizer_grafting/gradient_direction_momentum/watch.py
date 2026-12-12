"""Wake the authorized research thread on a failed service, stalled progress, or completed archive."""

import json
import subprocess
import sys
import time

from train import HERE, ROOT

sys.path.insert(0, str(HERE.parent / "training"))
import monitor


def active(name):
    return subprocess.run(["systemctl", "--user", "is-active", "--quiet", name]).returncode == 0


def reason():
    if (ROOT / "run-to-25.json").exists() and not (ROOT / "step25-reported.json").exists():
        if (HERE / "primary-aime_summary.json").exists():
            return "R1 轻量版第25步 AIME 已齐。请核验同一步 Momentum 主指标、配对区间和第10步固定的几何题及逐题差异是否延续，上传 GitHub 后写入 step25-reported.json，训练保持暂停。"
        if not active("opd-r1gd-aime25"):
            return "R1 第25步评测队列退出，请检查 opd-r1gd-fast 与 opd-r1gd-aime25、检查点和回执，从有效阶段继续，训练只到25步。"
        files = [ROOT / "driver.jsonl", ROOT / "launch.log", *ROOT.glob("25-aime*.log")]
        if time.time() - max(p.stat().st_mtime for p in files) > 1800:
            return "R1 轻量版第25步任务长时间无进度，请检查训练和评测日志。"
        return
    if (HERE / "REPORT.md").exists() and (HERE / "training_verification.json").exists():
        return "R1 轻量版50步和第10、25、50步AIME评测已完成。请核验第25步主指标、配对区间与每步训练记录，归档并上传 GitHub。"
    if (ROOT / "paused-after-20.json").is_file() and (HERE / "step10-aime_summary.json").is_file():
        if (ROOT / "step10-reported.json").is_file():
            return
        return "R1 轻量版已按用户要求停在第20步，第10步的 AIME24/25 已齐。请核验相对同一步 Momentum 的分差和配对区间，向用户报告。训练按要求保持暂停，完成报告后记下回执。"
    if (ROOT / "evaluated-25.json").is_file() and not (HERE / "primary-aime_summary.json").is_file():
        return "R1 轻量版第25步 AIME 主评测的8个分片已完成。请用同一配对协议核验主指标并告知用户，同时继续等待第10、50步评测。先把单步结果写入 primary-aime_summary.json，完整报告留待三步齐备。"
    fast = active("opd-r1gd-fast")
    if fast and not (ROOT / "transport-verified.json").is_file():
        log = ROOT / "driver.jsonl"
        rows = log.read_text().splitlines() if log.exists() else []
        if rows and rows[-1].endswith("}") and json.loads(rows[-1])["step"] >= 12:
            return "R1 轻量版已从第10步恢复并完成两步。请核对原状态恢复、实际步长和切换前后的训练耗时，将核验结果写入 transport-verified.json，继续监控。"
    if active("opd-r1gd-train") and subprocess.run(
        ["systemctl", "--user", "is-failed", "--quiet", "opd-r1gd-handoff"],
    ).returncode == 0:
        return "R1 轻量版加速切换服务退出，原训练仍在运行。请核验 opd-r1gd-handoff 日志并从有效检查点继续加速方案。"
    if active("opd-r1gd-train") or fast:
        state = ROOT / "driver.jsonl"
        timeout = 900
    elif active("opd-r1gd-handoff"):
        return
    elif active("opd-r1gd-eval") or active("opd-r1gd-eval-fast") or active("opd-r1gd-aime10"):
        files = [ROOT / "driver.jsonl", *ROOT.glob("*-aime*-*.log")]
        state = max((p for p in files if p.is_file()), key=lambda p: p.stat().st_mtime)
        timeout = 2100
    else:
        return "R1 轻量版训练或 AIME 服务退出。请查看 opd-r1gd-train、opd-r1gd-fast、opd-r1gd-eval、opd-r1gd-eval-fast 和最近有效检查点或评测回执，修复并继续。"
    if state.exists() and time.time() - state.stat().st_mtime > timeout:
        return "R1 轻量版服务长时间没有新进度。请检查训练与 AIME 日志、显卡和磁盘，并从有效阶段继续。"


if __name__ == "__main__":
    monitor.reason = reason
    monitor.HERE = HERE
    monitor.main()
