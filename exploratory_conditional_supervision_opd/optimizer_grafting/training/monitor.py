"""Wake the authorized research thread once on a failure, stall or completion."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from train import ROOT, HERE


def reason():
    status = (ROOT / "status").read_text().strip() if (ROOT / "status").exists() else ""
    if status.startswith("complete:") and (HERE / "results.json").exists():
        return "完整 A＋块级 grafting：50 步、五个检查点的真实历史更新诊断及长评测回执已完成，请核验结果、上传 GitHub 并交付。"
    if (
        status.startswith("failed:")
        or subprocess.run(
            ["systemctl", "is-active", "--quiet", "opd-graft-a50.service"]
        ).returncode
    ):
        return "完整 A＋块级 grafting 服务退出，请检查日志及已完成分片，修复后从有效阶段继续。"
    files = [
        ROOT / "status",
        ROOT / "pipeline.log",
        ROOT / "formal/launch.log",
        ROOT / "formal/driver.jsonl",
        *ROOT.glob("probe-*.json"),
        *ROOT.glob("eval-*.log"),
        *ROOT.glob("evaluation/GraftA/*/*.receipt.json"),
    ]
    latest = max((p.stat().st_mtime for p in files if p.exists()), default=time.time())
    if time.time() - latest > (3600 if "evaluation" in status else 1500):
        return "完整 A＋块级 grafting 长时间没有进展，请检查显卡、磁盘和当前阶段。"


def main():
    sys.path.insert(0, "/mnt/data3/ForkAudit/fork-branched-opd/conditional-feedback")
    from wake_client import Connector

    last = None
    while True:
        msg = reason()
        if msg and msg != last:
            try:
                c = Connector()
                try:
                    thread = os.environ["CODEX_THREAD_ID"]
                    c.request("thread/resume", dict(threadId=thread))
                    answer = c.request(
                        "turn/start",
                        dict(threadId=thread, input=[dict(type="text", text=msg)]),
                    )
                    assert answer["turn"]["id"]
                finally:
                    c.close()
                last = msg
                if (HERE / "results.json").exists():
                    return
            except Exception as e:
                print(type(e).__name__, flush=True)
        if not msg:
            last = None
        time.sleep(60)


if __name__ == "__main__":
    main()
