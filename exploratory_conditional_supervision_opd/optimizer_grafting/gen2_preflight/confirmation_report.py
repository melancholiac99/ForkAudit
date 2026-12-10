"""Summarize the preregistered fresh-prompt confirmation from paired raw scores."""
import json
import statistics
from pathlib import Path

folder = Path(__file__).resolve().parent
result = json.loads((folder / "confirmation.json").read_text())
lines = [
    "# 第二代 Grafting 冻结实验",
    "",
    "主实验比较同一检查点下的一次真实参数更新。指标为留出题上完整 A 的冻结原生目标改善量，越大越好。",
    "",
    "## 历史动量保护",
    "",
    "仅对新增正交动量做 Adam 预条件化，在三个分支均落后于第一代 Grafting。"
    "在第 25→26 步长回答分支的主面板上，改善量从 0.003137 降至 0.002453。"
    "只做半幅旋转也降至 0.002952。保持历史投影和新增分量的范数，仍然损失了可迁移的学习方向。"
    "详细配对区间、全部候选与原生历史步的结果见[主实验](REPORT.md)。",
    "",
    "## 块间步长分配",
    "",
    "将少量步长从当前梯度与历史动量一致性较低的块转给一致性较高的块，"
    "限定相同角色、形状与相近步长的块，并保持成对步长平方和。"
    "叠加固定 0.25 方向融合后，第 10→11 步独立面板较单用固定融合多改善 0.0000356。"
    "第 25→26 步长回答主面板的增量区间跨零。[开发阶段的全部结果](FACTOR_REPORT.md)",
    "",
    "## 预先登记的新题复核",
    "",
    "使用真实第 5 步优化器历史、新采样的 64 道训练题和另外 32 道评价题。"
    "训练回答上限 256，评价前缀最多 64 个回答位置。全部候选从同一模型独立出发。",
    "",
    "| 更新规则 | 第 5→6 步实际改善量 |",
    "|---|---:|",
]
labels = {"graft": "第一代 Grafting", "adam": "AdamW", "fixed": "固定融合 0.25",
          "forward": "固定融合＋正向分配", "reverse": "固定融合＋反向分配"}
for arm, label in labels.items():
    lines.append(f"| {label} | {statistics.mean(result['arms'][arm]):.7f} |")
lines.extend(["", "| 正向分配相对参照 | 配对差值 | 题级 95% 区间 |", "|---|---:|---:|"])
for arm, (mean, lo, hi) in result["contrasts"].items():
    lines.append(f"| {labels[arm]} | {mean:+.7f} | [{lo:+.7f}, {hi:+.7f}] |")
decision = ("组合方案通过预登记门槛，可进入长期训练验证。" if result["passed"] else
            "组合方案未通过预登记门槛，停止将全程启用此规则的版本推进到正式训练。")
lines.extend(["", decision, "", "区间刻画该次更新下的题间不确定性。所有检查点来自同一训练轨迹。"
              "本轮没有新的 50 步训练或 AIME、MATH500 任务成绩。",
              "", "[新题协议](CONFIRMATION.md) · [新题逐题结果](confirmation.json) · [复现入口](reproduce.sh)"])
(folder / "README.md").write_text("\n".join(lines) + "\n")
