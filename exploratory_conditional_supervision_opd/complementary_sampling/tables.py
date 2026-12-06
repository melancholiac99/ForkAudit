import json
import statistics
from pathlib import Path

root=Path(__file__).resolve().parent
stages=json.loads((root/'frozen_results.json').read_text())['stages']
print('|检查点|采样|Logit NMSE|参数 NMSE ± MCSE|参数 NRMSE|相对 I 的参数 NMSE 变化|参数梯度范数|与 A 的余弦|')
print('|---|---|---:|---:|---:|---:|---:|---:|')
for stage,data in stages.items():
    i=data['arms']['I']['gradient']['nmse']['mean']
    for name,row in data['arms'].items():
        g=row['gradient'];e=g['nmse']
        print(f"|{stage}|{name}|{row['logit']['nmse']['mean']:.3f}|{e['mean']:.5f} ± {e['mcse']:.5f}|{g['nrmse']:.2%}|{e['mean']/i-1:+.2%}|{g['norm']['mean']:.4f}|{g['cosine']['mean']:.5f}|")
print('\n|检查点|配对对照|参数 NMSE 差 ± MCSE|')
print('|---|---|---:|')
for stage,data in stages.items():
    for pair,d in data['paired_parameter_nmse'].items():
        print(f"|{stage}|{pair}|{d['mean']:+.6f} ± {d['mcse']:.6f}|")
print('\n|检查点|分组|同排名 ID 重合|Top-1 重合|条件概率 L1|同轨迹位置对|组内全属同一轨迹|平均分组耗时|分组峰值¹|')
print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
for stage,data in stages.items():
    for name in ['C-Random','C-Similar']:
        g=data['arms'][name]['grouping']
        print(f"|{stage}|{name}|{statistics.mean(g['rank_match']):.2%}|{g['rank_match'][0]:.2%}|{g['conditional_l1']:.3f}|{g['same_trajectory_pair']:.2%}|{g['all_one_trajectory']:.3%}|{g['group_seconds']:.3f} s|{g['traced_group_peak_bytes']/2**20:.1f} MiB|")
print('\n¹ 驱动端 tracemalloc 记录的分组新增峰值，不含模型、预存学生数据和后续 GPU 反传。')
print('\n|Base 首步|实际 AdamW 更新 NMSE|实际更新 NRMSE|实际更新余弦|')
print('|---|---:|---:|---:|')
for name,d in stages['base']['arms'].items():
    u=d['update']
    print(f"|{name}|{u['nmse']['mean']:.4f}|{u['nrmse']:.2%}|{u['cosine']['mean']:.4f}|")
