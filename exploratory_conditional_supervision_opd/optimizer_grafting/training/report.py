import json
from pathlib import Path
import shutil
from train import ROOT, HERE
import numpy as np
import hashlib


def main():
    score = json.loads((HERE / "evaluation.json").read_text())
    stage = ROOT / "formal"
    logs = [
        json.loads(line) for line in (stage / "driver.jsonl").read_text().splitlines()
    ]
    assert [r["step"] for r in logs] == list(range(1, 51))
    shutil.copyfile(stage / "argv.json", HERE / "formal_argv.json")
    shutil.copyfile(stage / "driver.jsonl", HERE / "driver.jsonl")
    probes = [
        json.loads((ROOT / f"probe-{s}.json").read_text()) for s in (1, 5, 10, 25, 50)
    ]
    eval_manifest = {}
    for f in sorted((ROOT / "evaluation/GraftA").glob("*/*.receipt.json")):
        eval_manifest[str(f.relative_to(ROOT))] = json.loads(f.read_text())
    assert len(eval_manifest) == 12
    manifests = {}
    for p in probes:
        d = stage / "snapshots" / str(p["step"])
        manifests[str(p["step"])] = {
            str(f.relative_to(ROOT)): dict(
                bytes=f.stat().st_size,
                index_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
            )
            for f in d.glob("*.json")
        }
        assert len(manifests[str(p["step"])]) == 4
    out = dict(
        benchmarks=score,
        probes=probes,
        checkpoint_indexes=manifests,
        evaluation_receipts=eval_manifest,
        measured_step_seconds=sum(r["data"]["timing_s/step"] for r in logs),
    )
    (HERE / "results.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    lines = [
        "# 完整 OPD 的块级动量方向实验",
        "",
        "沿用历史种子 42，使用完整 A 监督、每题一条 on-policy 轨迹、2048 回答上限训练 50 步。优化器保留每个逻辑张量的 Adam 自适应步长，并沿一阶矩方向更新。",
        "",
        "| 模型 | AIME24 | AIME25 | AIME Macro | MATH500 |",
        "|---|---:|---:|---:|---:|",
    ]
    for a in ("Base", "A", "GraftA"):
        nums = [score[k][a]["accuracy"] for k in ("aime24", "aime25")] + [
            score["aime_macro"][a],
            score["math500"][a]["accuracy"],
        ]
        lines.append("| " + a + " | " + " | ".join(f"{n:.2%}" for n in nums) + " |")
    lines += ["", "新组相对历史 A 的题级配对差值（百分点，95% 区间）", ""]
    for k in ("aime_macro", "math500"):
        d, lo, hi = score["paired_pp"][k]["A"]
        lines.append(f"- {k} {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    lines += [
        "",
        "| 步 | AdamW 留出目标改善 | graft 留出目标改善 | 两步余弦 |",
        "|---:|---:|---:|---:|",
    ]
    for p in probes:
        a, b = p["mean"]
        lines.append(f"| {p['step']} | {a:+.6f} | {b:+.6f} | {p['move_cosine']:.4f} |")
    lines += [
        "",
        "每一步对照使用同一入步参数、裁剪梯度和真实优化器历史，逐字节重建原生 AdamW 候选及实走的 graft 更新。留出面板包含 32 题，每题 64 个回答位置。每次用该步起点的 Top-16 和完整词表归一化的师生概率构造冻结目标。该面板的归约和题目与原先对半实验不同。各步是 graft 训练轨迹上的条件对照，最终评测使用独立长推理协议。题级区间只反映采样题目，不含训练种子波动。",
    ]
    (HERE / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
