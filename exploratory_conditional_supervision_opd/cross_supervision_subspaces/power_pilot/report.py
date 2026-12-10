import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
load=lambda name:json.loads((here/name).read_text())
cal=load('calibration.json'); st=load('stability.json')
arms={a:load(a+'.json') for a in ('flat','original','sharp')}
ids=load('../long_budget/manifest.json')['ids'][:8]
old=load('../panel.json')['oracle']
reference={}
import gzip
with gzip.open(here.parent/'long_budget/rows16/oracle-0.jsonl.gz','rt') as f:
    reference={r['id']:r['correct'][0] for r in map(json.loads,f)}
lines=['# A-only 谱形状对照与跨题批稳定性预检','',
'本轮复用 Base 和第 50 步检查点，无训练。选择已看过的 64 题面板前 8 题、4096 个新 token，以限制耗时。此结果仅为探索性短测。相同八题、FP32、相同批处理及逐题 EOS；另有 48 题冻结教师偏好诊断。','',
'| 组 | γ | 前四个方向占比 | 相对原谱距离 | 偏好 MSE 改善 | A / F 改善 | 正确 /8 | 触及 4K |','|---|---:|---:|---:|---:|---:|---:|---:|']
for k,r in arms.items():
    assert [x['id'] for x in r['rows']]==ids
    s=cal['stats'][k]['all']; ms=np.mean(r['panel'],axis=0)
    lines.append(f"| {k} | {cal['gamma'][k]:.5f} | {s['head4']:.2%} | {s['distance']:.5f} | {ms[0]:.4f} | {ms[1]:.5f} / {ms[2]:.5f} | {sum(x['correct'] for x in r['rows'])} | {sum(x['length']==4096 for x in r['rows'])} |")
assert np.max(np.abs(np.array(old['metrics'])-arms['original']['panel']))<.001
lines+=['',f"同批重跑原谱与归档 4K 正误相同的题数为 {sum(x['correct']==reference[x['id']] for x in arms['original']['rows'])}/8。"]
for k in ['flat','sharp']:
    ref=arms['original']['rows']
    wins=[a['id'] for a,b in zip(arms[k]['rows'],ref) if a['correct'] and not b['correct']]
    losses=[b['id'] for a,b in zip(arms[k]['rows'],ref) if b['correct'] and not a['correct']]
    lines.append(f'{k} 相对原谱独赢题号 {wins}，独输题号 {losses}。')
lines+=['','逐矩阵恢复 Frobenius 范数，全局对原谱距离等大。各模块族的绝对距离如下；词嵌入和输出头分别计算。','','| 模块 | flat | sharp |','|---|---:|---:|']
for m in cal['stats']['flat']:
    if m!='all':lines.append(f"| {m} | {cal['stats']['flat'][m]['distance']:.5f} | {cal['stats']['sharp'][m]['distance']:.5f} |")
lines+=['','## 控制 A 能量与 A 梯度后的跨批梯度复现','',
'固定 A 的前 16 个方向，在 Base 上计算每题、每种监督的实际梯度投影。64 道唯一题按种子分成 32/32，每题固定 24 个位置。每个矩阵、每个监督、每半批先按方向系数 RMS 归一化。取 C/G/F/R 有符号系数平均，剔除截距、log 奇异值及其平方、该半批 A 有符号梯度可线性解释的部分。该残差是候选稳定性信号。两个半批独立估计，所有回归均未用数学解题标签。','',
f"九个预定矩阵的跨批残差相关中位数为 {st['median']:.3f}。只在相邻秩对内打乱另一半批方向标签得到的中位数参考范围为 {st['adjacent_shuffle_95'][0]:.3f} 至 {st['adjacent_shuffle_95'][1]:.3f}；这是置换参照区间，不是重复训练置信区间。",'',
'| 矩阵 | 跨批相关 |','|---|---:|']
for m,r in zip(st['modules'],st['correlation']):lines.append(f'| {m} | {r:.3f} |')
lines+=['',f"留一矩阵拟合，分别用第一/第二半批预测另一半批的 A 梯度系数。加入残差后相对基线的均方误差降低率分别为 {st['relative_mse_reduction'][0]:.2%}、{st['relative_mse_reduction'][1]:.2%}（负值表示变差）。复现性、预测 A 的价值以及实际解题价值是三个独立问题。两半共享模型、方向和监督规则；没有独立种子和任务收益证明。",'','## 复现','','依次运行 calibrate.py、run_pilot.py flat / sharp / original、stability.py 和 report.py。路径及模型输入见上级 weights.py 与 inputs.sha256；稳定性题批使用 pc_fusion/cache.sha256 对应的 Base.pt。保留逐题投影、冻结配置和逐题得分。']
single=load('single_controls.json')
lines+=['','事后单监督对照：在相同两折、相同控制变量和留一矩阵预测中，只加入单组监督残差时，独立 A 系数预测误差降低率如下。此表用于检查均值是否提供独立优势。','','| 来源 | 方向一 | 方向二 |','|---|---:|---:|']
for source,values in single.items():lines.append(f'| {source} | {values[0]:.2%} | {values[1]:.2%} |')
lines+=['','G 的构造本身使用 A 的局部梯度轴。以上预测是跨题的，但 G 的定义与 A 有关。各监督可复现的差异也可能受同一个学生 Jacobian 影响。此轮没有实施按稳定性重新加权的任务干预。后续应在相同能量档和相同位移下，把跨监督评分与 G 单组评分、档内打乱及本轮 A-only 对照比较。']
(here/'REPORT.md').write_text('\n'.join(lines)+'\n')
