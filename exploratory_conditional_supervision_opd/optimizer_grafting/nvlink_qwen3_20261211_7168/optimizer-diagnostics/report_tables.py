from pathlib import Path
import csv
import json
import statistics
import sys

ARMS = ('adam', 'graft')
NAMES = {'adam': 'AdamW', 'graft': 'Grafting'}
root = Path(sys.argv[1])
summary = json.loads((root/'efficiency.json').read_text())
with (root/'online.csv').open() as stream:
    online = list(csv.DictReader(stream))

print('## 固定前缀与累计移动效率\n')
print('| 步数 | 优化器 | 固定 loss | 全词表熵 (nat) | KL 到 Base (nat) | 累计参数移动 | 累计移动效率 |')
print('| ---: | --- | ---: | ---: | ---: | ---: | ---: |')
base = summary['base']
print(f"| 0 | Base | {base['fixed_loss']['mean']:.6f} | {base['fixed_entropy']['mean']:.6f} | 0 | 0 | — |")
for step, checkpoint in summary['checkpoints'].items():
    for arm in ARMS:
        r = checkpoint[arm]
        print(f"| {step} | {NAMES[arm]} | {r['fixed_loss']['mean']:.6f} | {r['fixed_entropy']['mean']:.6f} | "
              f"{r['fixed_kl_to_base']['mean']:.6f} | {r['update_path']:.6f} | {r['cumulative_efficiency']['mean']:.6f} |")

print('\n按固定题目配对重采样，Grafting 减 AdamW 的累计移动效率差值如下。\n')
for step, checkpoint in summary['checkpoints'].items():
    delta = checkpoint['grafting_minus_adam_efficiency']
    lo, hi = delta['ci95']
    print(f"- 第 {step} 步为 {delta['mean']:+.6f}，95% 区间 [{lo:+.6f}, {hi:+.6f}]。")

print('\n## 训练资源与裁剪\n')
print('| 步数 | 优化器 | 占卡 GPU-hours | 步内 GPU-hours | 累计回答 token | 累计非 padding 输入 token | 裁剪更新比例 | 已分配峰值 (GiB) | 每 GPU-hour 的固定 loss 改善 | 每百万回答 token 的改善 |')
print('| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
for step, checkpoint in summary['checkpoints'].items():
    for arm in ARMS:
        a = checkpoint[arm]
        r = a['resources']
        wall = r['allocated_gpu_hours_to_save']
        allocation = f'{wall:.3f}' if wall is not None else '—'
        gain_per_hour = a['loss_gain_per_allocated_gpu_hour']
        rate = f"{gain_per_hour['mean']:.5f}" if gain_per_hour is not None else '—'
        print(f"| {step} | {NAMES[arm]} | {allocation} | {r['step_counted_gpu_hours']:.3f} | "
              f"{r['response_tokens_cumulative']:,} | {r['nonpadding_input_tokens_cumulative']:,} | "
              f"{r['grad_clipped_fraction']:.0%} | {r['train_max_allocated_gib']:.2f} | {rate} | "
              f"{a['loss_gain_per_million_response_tokens']['mean']:.5f} |")

print('\n## 在线训练轨迹\n')
print('| 步数 | AdamW 在线熵 | Grafting 在线熵 | AdamW 裁剪前范数 | Grafting 裁剪前范数 |')
print('| ---: | ---: | ---: | ---: | ---: |')
for lo, hi in ((1,1), (2,5), (6,10), (11,25), (26,40), (41,50)):
    values = {}
    for arm in ARMS:
        rows = [row for row in online if row['arm'] == arm and lo <= int(row['step']) <= hi]
        values[arm] = {key: statistics.mean(float(r[key]) for r in rows)
                       for key in ('onpolicy_entropy', 'preclip_grad_norm')}
    vals = [values[arm][key] for key in ('onpolicy_entropy', 'preclip_grad_norm') for arm in ARMS]
    print(f"| {lo}–{hi} | " + " | ".join(f'{x:.5f}' for x in vals) + " |")
