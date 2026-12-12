from pathlib import Path
import json
summary=json.loads(Path('summary.json').read_text())
D=summary['results']
s=D['Qwen3']
audit=json.loads(Path('signal-audit.json').read_text())
def scaled(row,key):return f"{row[key]*1e6:+.3f}"
def ci(row):return '[%+.3f, %+.3f]'%tuple(v*1e6 for v in row['ci95'])
lines=['# Qwen3-1.7B · 2048 Global Momentum 当前策略跨题回放','',
f"**{summary['prediction1']}。** 两步等权平均 Δ 为 {scaled(s,'delta')} × 10⁻⁶，配对 95% 区间为 {ci(s)} × 10⁻⁶。差值统一为 Momentum 减当前梯度方向，正值表示历史动量有利。仅运行 Qwen3，预测二保留未检验。",'',
'## 有限步和一阶预测','',
'每个改善值均为留出批更新前 loss 减更新后 loss。G_M、G_G、Δ、区间及 T 的单位均为 10⁻⁶ 每回答 token。T̃ 无量纲。','',
'| 步与源→留出 | G_M | G_G | Δ | Δ 的配对 95% 区间 | T | T̃ |','|---|---:|---:|---:|---:|---:|---:|']
for key,row in D.items():
    lines.append(f"| {key} | {scaled(row,'G_M')} | {scaled(row,'G_G')} | {scaled(row,'delta')} | {ci(row)} | {scaled(row,'T')} | {row['Tnorm']:+.6f} |")
lines+=['','## 等半径与方向核验','','| 折 | 留出 token | cos(m_k,g) | cos(m′,h) | cos(g,h) | r | M 衰减前 | G 衰减前 | M 实移 | G 实移 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for key,row in D.items():
    if 'M' not in row:continue
    lines.append(f"| {key} | {row['tokens']} | {row['cos_old_g']:.6f} | {row['cos_M']:.6f} | {row['cos_G']:.6f} | {row['r']:.9f} | {row['M']['pre_decay']:.9f} | {row['G']['pre_decay']:.9f} | {row['M']['actual']:.9f} | {row['G']['actual']:.9f} |")
assert all(row[a]['max_error']==0 for row in D.values() if 'M' in row for a in 'MG')
mismatch=[key for key,row in D.items() if 'M' in row and row['T']*row['delta']<0]
lines+=['','T 和 Δ 异号的折为 '+('、'.join(mismatch) or '零折')+'。一步胜负以 Δ 为准。','',
'## 实施与范围','',
'事前登记见 [PREREGISTRATION.md](PREREGISTRATION.md)。原轨迹为上级目录 momentum-50，检查点为 checkpoints/global_step_{10,25}/actor，权重取同一步合并的 FP32 导出。核对四分片、步号、FP32 exp_avg 和固定 α=0.03661306551206981。源批使用原四卡动态微批聚合与全局裁剪。β=0.9，学习率 1e−6，解耦衰减系数 0.01。两臂都执行原生乘法，FP32 下乘数 0.99999999 舍入为 1。','',
'种子 42。DAPO-Math-17K 前 8192 行全部排除，覆盖原 50 步训练和校准，另排除已存固定面板与 AIME24/25，按题号、规范化文本和字符片段重叠去重。相同 128 题各状态重新生成，A/B 各 64。每题一条，非思考模式，温度 1，上限 2048。教师沿用 Keven16/Qwen3-4B-Non-Thinking-RL-Math-Step500。未使用旧回答。','',
'原训练后端的临时副本仅采样和捕获梯度，跳过参数更新。原生 Student Top-16 支持集、旧概率、教师对数概率及完整 A 均冻结。留出评分沿用共同前缀回放口径，在原检查点 FP32 前向固定比率分母，两臂共用。对全词表归一化，按 token 汇总 16 项裁剪代理损失。h 对同一目标求未裁剪梯度。每折先写 prediction.json，再执行两臂。M 在合并参数上调用原生 step，分布式归约改为单卡恒等操作，逐参数与公式比对最大绝对误差为零。G 从同一份 FP32 初值重新出发。所有候选仅在内存中生效。','',
'每折内按回答 token 加权，折间等权，两步等权。配对 bootstrap 按留出折分层，种子 42，共 10,000 次。按题重采样后重算分母，两个状态共用抽样索引。区间条件于该训练轨迹、源批更新和生成回答，不覆盖重训、重采样回答或更换源批的不确定性。一步局部结果不能推出长期 AIME 变化。','',
'各折目录含回答 token ID、逐题损失总和与 token 数、预测和实际位移。questions.json 给出行号、题号与提示哈希，signal-audit.json 记录面板哈希和监督复核。原始张量保留在数据盘。可运行 summarize.py 和 report.py 重算统计及本文。']
Path('README.md').write_text('\n'.join(lines)+'\n')
interpretation="""第 10 步两折一致。沿真实动量方向更新后留出 loss 上升，等长的当前梯度方向令其下降。第 25 步两臂平均都令留出 loss 上升，动量少升一些，差值区间跨零。总体结果主要由第 10 步驱动，不能概括成每个阶段都由当前梯度方向占优。

四折旧动量与当步梯度的余弦均为负，均值 −0.07747。加入当步梯度后，动量方向与留出梯度的余弦均为正，但均低于当前梯度方向。第 25 步 A→B 的一阶预测偏向当前梯度，实际有限步却由动量胜出，两臂都使该折 loss 上升。该例显示一阶近似在原生步长下可能改变胜负判断。"""
lines[3:3]=['',interpretation]
Path('README.md').write_text('\n'.join(lines)+'\n')
