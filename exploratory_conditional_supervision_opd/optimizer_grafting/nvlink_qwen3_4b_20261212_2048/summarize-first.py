import json,hashlib,numpy as np
from pathlib import Path
from itertools import combinations
folds=[json.loads(Path(f'first-fold{i}.json').read_text()) for i in (0,1)]
methods=['adam','graft','momentum']
labels=dict(adam='AdamW',graft='Grafting',momentum='Momentum')
panel=Path('panel.json')
prior=Path('../qwen3-grafting-gen1-nvlink-7168/optimizer-diagnostics/direction-replay/factorial-run/factorial-results/base-0.json')
old=json.loads(prior.read_text())
assert old['panel_sha256']==hashlib.sha256(panel.read_bytes()).hexdigest()
for i,f in enumerate(folds):
    assert f['fold']==i and len(f['rows'])==16
    assert f['source_questions']==old['folds'][i]['source_questions']
    assert [r['question'] for r in f['rows']]==folds[1-i]['source_questions']
    assert not set(f['source_questions'])&set(folds[1-i]['source_questions'])
rng=np.random.default_rng(42)
draws=[rng.integers(16,size=(10000,16)) for _ in folds]
def totals(key):
    c=[np.array([r[key] for r in f['rows']]) for f in folds]
    return np.array([a.sum() for a in c]),sum(a[d].sum(1) for a,d in zip(c,draws))
token,nt=totals('tokens')
assert token.sum()==44686
before=totals('before_loss_sum')[0].sum()/token.sum()
def ci(x):return np.quantile(x,[.025,.975]).tolist()
boot={};results={};contrasts={}
lines=['# Qwen3-4B Base 首步跨题留出收益','',f'固定 32 题、{token.sum():,} 个回答 token，沿用 1.7B 回放的两折划分。使用 4B Base 重新冻结 Student Top-16 与教师信号。每折只用 16 道源题算梯度，其余 16 题计算更新前后的真实目标差。正值表示 loss 下降。','',f'初始固定 loss 为 {before:.8f}。FP32 权重与矩阵运算，FP64 目标。按回答 token 加权，95% 区间按折分层、按题配对重采样 10,000 次。','', '| 方法 | 折 0 → 1 | 折 1 → 0 | 总改善 | 95% 区间 | 更新后 loss | 位移 0 → 1 | 位移 1 → 0 |','|---|---:|---:|---:|---:|---:|---:|---:|']
for m in methods:
    q,b=totals(m)
    gain=q.sum()/token.sum()
    boot[m]=b/nt
    lo,hi=ci(boot[m])
    moves=[f['moves'][m] for f in folds]
    results[m]=dict(gain=gain,ci95=[lo,hi],folds=(q/token).tolist(),moves=moves,loss=before-gain)
    lines.append(f'| {labels[m]} | {q[0]/token[0]:+.7f} | {q[1]/token[1]:+.7f} | {gain:+.7f} | [{lo:+.7f}, {hi:+.7f}] | {before-gain:.7f} | {moves[0]:.7f} | {moves[1]:.7f} |')
lines.extend(['','| 配对改善差 | 点估计 | 95% 区间 |','|---|---:|---:|'])
for b,a in combinations(methods,2):
    delta=results[a]['gain']-results[b]['gain']
    lo,hi=ci(boot[a]-boot[b])
    contrasts[a+'_minus_'+b]=dict(delta=delta,ci95=[lo,hi])
    lines.append(f'| {labels[a]} − {labels[b]} | {delta:+.7f} | [{lo:+.7f}, {hi:+.7f}] |')
lines.extend(['','梯度裁剪阈值 1，AdamW 学习率 1e−6，解耦衰减 0.01，β₁ = 0.9。Grafting 每个张量对齐 Adam 的更新范数。Momentum 每折仅用本折源梯度对齐 Adam 全局更新范数，正式训练另用首个 64 题 batch 校准。首步偏差修正后动量与当前梯度方向相同，两者的差别来自张量间的尺度分配。','', '本测量复用历史固定回答。结论限于该面板的一步局部迁移，长期准确率由独立 AIME 评测检验。','', '[逐题数据及统计量](first-step.json)'])
rows=[row for f in folds for row in f['rows']]
wins=sum(row['momentum']>row['graft']>row['adam'] for row in rows)
g,m=[100*(results[k]['gain']/results['adam']['gain']-1) for k in ['graft','momentum']]
lines[2:2]=[f'**{wins}/32 道留出题的首步改善均为 Momentum > Grafting > AdamW。** 相对 AdamW，Grafting 多改善 {g:.2f}%，Momentum 多改善 {m:.2f}%。同一折内三种方法的实际全局参数位移相对差异小于 0.001%。首步没有历史梯度累积，差异已出现在全局、逐张量和逐坐标的尺度分配上。','']
lines.extend(['','与常规固定面板评分的数值差异来自精度设置。这里使用最高 FP32 矩阵精度，常规固定面板评分允许 TF32。所有首步改善均与本次 FP32 基线配对。'])
Path('FIRST_STEP.md').write_text('\n'.join(lines)+'\n')
tmp=Path('first-step.tmp')
tmp.write_text(json.dumps(dict(panel_sha256=old['panel_sha256'],before=before,results=results,contrasts=contrasts,folds=folds),indent=2,allow_nan=False)+'\n')
tmp.replace('first-step.json')
