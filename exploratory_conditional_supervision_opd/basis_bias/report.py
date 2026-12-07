import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/'results.json').read_text())
lines=['# 固定 C 的跨基底系统偏差','',
'完整 A 为参照，每个基底固定用于批次内全部位置。每个状态保留相同 16 个学生候选，C 仍使用 8 个教师矩和均匀化头部先验。Base、A@25 各使用经哈希核对的一个 64 轨迹批次。','',
'## 跨基底偏差与方差','',
'对任一空间的误差向量 e，系统偏差能量以不同基底之间的平均内积估计。单基底平均平方误差减去该值估计基底方差。未经修正的八基底均值平方仍含约八分之一的基底方差。下表能量均除以同空间 A 的平方范数；局部 logit 空间拼接实际归约权重下各位置的全词表梯度，保留长尾平方贡献。反馈空间另列学生候选概率加权的原始 log-ratio。','',
'|检查点|空间|单基底平均相对 MSE|均值的表观相对 MSE|修正后偏差相对 MSE [约 95% 区间]|基底方差 / A 能量|系统偏差相对 RMS|',
'|---|---|---:|---:|---:|---:|---:|']
for stage,r in data.items():
    for space,title in [('feedback','log-ratio'),('logit','逐位置 logit 梯度'),('parameter','聚合参数梯度')]:
        v=r[space]
        b=v['systematic_relative_mse']
        lo,hi=b['interval']
        rms='未定义' if v['systematic_relative_rms'] is None else format(v['systematic_relative_rms'],'.2%')
        lines.append(f"|{stage}|{title}|{v['total_relative_mse']['estimate']:.4f}|{v['naive_mean_relative_mse']['estimate']:.4f}|{b['estimate']:.4f} [{lo:.4f}, {hi:.4f}]|{v['basis_variance_over_reference']['estimate']:.4f}|{rms}|")
lines+=['','## 各固定基底的相对 RMS 误差','','|基底种子|Base 局部 logit|Base 聚合参数|A@25 局部 logit|A@25 聚合参数|','|---:|---:|---:|---:|---:|']
for i,seed in enumerate(data['base']['seeds']):
    lines.append('|'+str(seed)+'|'+ '|'.join(f"{data[s][k]['individual_relative_rms'][i]:.2%}" for s in data for k in ('logit','parameter'))+'|')
lines+=['','## 系统偏差的聚合系数','',
'κ 的分子为聚合参数空间的跨基底内积。分母在每个 token 乘独立随机符号后，以同一符号抽样下的跨基底内积估计，再对 8 次符号抽样取平均。该运算同时去除有限基底对分子及分母的上偏。κ 是两项估计的比值。基底及符号的不确定性分别用删除一项的 jackknife 与 t₇ 近似计算，两个区间各自以另一组抽样固定为条件。','']
for stage,r in data.items():
    kb,ks=r['kappa_basis_uncertainty'],r['kappa_sign_uncertainty']
    lines.append(f"- {stage} 系统偏差 κ = {kb['estimate']:.2f}，基底不确定区间 [{kb['interval'][0]:.2f}, {kb['interval'][1]:.2f}]，符号不确定区间 [{ks['interval'][0]:.2f}, {ks['interval'][1]:.2f}]。同批历史 A 的 κ = {r['reference_kappa']:.2f}。")
lines+=['','## 判读','']
for stage,r in data.items():
    v=r['logit']['systematic_relative_mse']
    if v['interval'][0]<=0:
        lines.append(f"- {stage} 的局部 logit 系统偏差平方区间包含零。八个基底不足以确定局部偏差很大，也不足以断定其消失。")
    if r['parameter']['systematic_relative_mse']['interval'][0]>0:
        lines.append(f"- {stage} 的聚合参数偏差相对 RMS 点估计为 {r['parameter']['systematic_relative_rms']:.2%}，平方能量的基底 jackknife 区间下界为正。")
    if min(r['signed_bias_energy_draws'])<=0 or r['kappa_basis_uncertainty']['interval'][0]<=0:
        lines.append(f"- {stage} 的系统偏差 κ 对有限基底或符号抽样较敏感。分母为扣除方差后的交叉内积，接近零时比值不稳定。")
lines+=['','这些区间刻画固定批次上的抽样误差，每个检查点只有一个批次；两个检查点共用基底种子。跨基底期望用于诊断，训练 C 的完整过程始终固定一个基底。本实验没有更新参数，也没有测量其他基底的任务成绩。','',
'[原始 Gram 矩阵、每基底求解残差与运行记录](results.json) · [方案](PROTOCOL.md)']
(HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
