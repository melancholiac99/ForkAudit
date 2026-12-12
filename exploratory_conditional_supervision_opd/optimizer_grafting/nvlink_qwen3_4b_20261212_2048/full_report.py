from pathlib import Path
import json
import sys

from curves import eval_curves

ROOT = Path(__file__).resolve().parent
def read(name):
    return json.loads((ROOT / name).read_text())

summary = sys.argv[1] if len(sys.argv) > 1 else "results.json"
run = read(summary)
scores = run["results"]
intervals = run["intervals"]
names = {"adam": "AdamW", "momentum": "Momentum", "graft": "Grafting"}
lines = [
    "# Qwen3-4B OPD 规模泛化",
    "",
    "两年各 30 题，每题 12 次，Non-thinking，temperature 0.7，top-p 0.95，关闭 top-k，生成上限 38,912 token。"
    "训练为全参数 Student Top-16 OPD，DAPO-Math-17K，batch 64，生成上限 2,048。"
    "第 10 步每卡并发上限 40。第 25 步 Momentum 与 Grafting 使用 64，AdamW 有 168 条沿用 40，其余使用 64。",
    "",
    "| 检查点 | AIME24 | AIME25 | 平均 | 正确/总数 | 平均 token | 缺答 | 触顶 |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]
for key, row in scores.items():
    assert row["total"] == 720
    budgets = read(f"eval-step{key.rsplit('_', 1)[1]}/{key.rsplit('_', 1)[0]}-budget.json")
    checks = next(iter(budgets["arms"].values()))["checks"]
    assert checks["stored_correct"] == row["correct"]
    lines.append(f"| {key} | {row['accuracy']['2024']:.2%} | {row['accuracy']['2025']:.2%} | {row['macro']:.2%} | {row['correct']}/720 | {row['average_tokens']:,.0f} | {row['missing_boxed_answer']} | {row['length_capped']} |")
lines += ["", "## 同步配对差值", "", "按年份分层，对题目配对重采样 10,000 次。区间单位为百分点。", ""]
for step in (10, 25):
    for left, right in (("momentum", "adam"), ("graft", "adam"), ("graft", "momentum")):
        effect = intervals[f"{left}_{step}_minus_{right}_{step}"]
        lower, upper = [100 * x for x in effect["ci95"]]
        lines.append(f"- 第 {step} 步 {names[left]} 减 {names[right]} 为 {100*effect['delta']:+.2f} [{lower:+.2f}, {upper:+.2f}]。")
lines += ["", "![固定前缀和 AIME 收敛曲线](efficiency.svg)", "",
          "| 检查点 | 固定前缀 loss | 训练 GPU 小时 | 训练回答 token | 累计参数位移 | 熵 | 梯度范数 | 分配峰值 GiB |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
for key, row in scores.items():
    if "train" in row:
        t = row["train"]
        lines.append(f"| {key} | {row['fixed']['loss']:.6f} | {t['gpu_hours']:.3f} | {t['answer_tokens']:,} | {t['distance']:.5f} | {t['entropy']:.5f} | {t['grad_norm']:.5f} | {t['allocated_gb']:.2f} |")
lines += ["", "## 测试预算", "",
          "以下比例来自同一批长回答的前缀，记录预算内至少出现一次正确框答的样本。", "",
          "| 步 | token 上限 | AdamW | Momentum | Grafting |",
          "|---:|---:|---:|---:|---:|"]
for step in (10, 25):
    budget = read(f"eval-step{step}/paired-budget.json")
    for token in ("4096", "8192", "16384", "38912"):
        values = [f"{budget[token][a]['fraction']:.2%}" for a in names]
        lines.append(f"| {step} | {int(token):,} | {' | '.join(values)} |")
if "teacher_0" not in scores:
    lines += ["", "教师完整评测暂缓，已生成的回答保留在运行目录。"]
eval_curves(summary)
(ROOT / "FULL_REPORT.md").write_text("\n".join(lines) + "\n")
