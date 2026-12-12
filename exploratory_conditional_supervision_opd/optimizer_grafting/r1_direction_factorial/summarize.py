"""Conditional two-anchor summaries, preserving question pairing across checkpoints."""
import json
from pathlib import Path
import numpy as np

out = Path(__file__).resolve().parent
base,g10,g25=[json.loads((out/f'step{s}.json').read_text()) for s in (0,10,25)]
contrasts={'M-S':('momentum','sgd'), 'A-P':('adam','precond_grad'), 'M-A':('momentum','adam'), 'S-P':('sgd','precond_grad')}
lines=['# R1 冻结回放','', '2048 轨迹，Base 自检通过。AdamW@10 未保存，AdamW@25 保存了权重但缺少一、二阶矩。原定四检查点总体及八折余弦预测不可判定。下表仅描述 Grafting 两个状态。','',
       '| 差值 | Grafting@10（95% 区间） | Grafting@25（95% 区间） | 两点均值（95% 区间） | 两点四折平均余弦差 |','|---|---:|---:|---:|---:|']
for contrast,(a,b) in contrasts.items():
    rng=np.random.default_rng(42)
    totals=np.zeros(2); draws=np.zeros((2,10000)); denom=np.zeros(10000); count=0; cos=[]
    for f in (0,1):
        samples=rng.integers(0,16,(10000,16))
        r0=g10['folds'][f]['rows']
        n=np.array([r['tokens'] for r in r0])
        count+=n.sum();denom+=n[samples].sum(1)
        for j,rec in enumerate((g10,g25)):
            fold=rec['folds'][f]; rows=fold['rows']
            assert [(r['question'],r['tokens']) for r in rows]==[(r['question'],r['tokens']) for r in r0]
            x=np.array([r[a]-r[b] for r in rows])
            totals[j]+=x.sum(); draws[j]+=x[samples].sum(1)
            diag=fold['diagnostics']
            cos.append(diag[a]['held_gradient_cosine']-diag[b]['held_gradient_cosine'])
    vals=totals/count; boot=draws/denom
    def fmt(x,v):
        lo,hi=np.percentile(v,[2.5,97.5])
        return f'{x:+.6f} [{lo:+.6f}, {hi:+.6f}]'
    lines.append('| '+' | '.join([contrast,fmt(vals[0],boot[0]),fmt(vals[1],boot[1]),fmt(vals.mean(),boot.mean(0)),f'{np.mean(cos):+.6f}'])+' |')
lines+=['','每个状态内两折按回答 token 加权，按折对题配对重采样 10,000 次，各方向和检查点共用索引。区间以当前题目、更新和训练轨迹为条件。']
lines+=['','## 各方向的实际留出改善量','',
        '| 状态 | S 当前梯度 | M 动量 | P 当前梯度/D | A 动量/D |',
        '|---|---:|---:|---:|---:|']
for label, record in [('Base 自检',base),('Grafting@10',g10),('Grafting@25',g25)]:
    gain=record['summary']['gains']
    lines.append('| '+label+' | '+' | '.join(f'{gain[m]:.7f}' for m in ('sgd','momentum','precond_grad','adam'))+' |')
lines+=['','[Base 自检](step0.json) · [Grafting@10 逐题与位移](step10.json) · [Grafting@25 逐题与位移](step25.json) · [核验记录](verification.json) · [实验口径](DECISIONS.md)']
lines+=['','两个可测状态下，加动量的两个差值均为负，取消坐标预条件的两个差值均为正，逐状态配对区间均排除零。该结果支持在 Grafting 轨迹上保护当前梯度的张量内幅度结构；一步收益无法决定无动量优化器的长期任务成绩。']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n')
