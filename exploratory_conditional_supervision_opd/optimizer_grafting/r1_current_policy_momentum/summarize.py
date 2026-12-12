"""Question-paired CI using the same fold draws at both checkpoints."""
import hashlib
import numpy as np
from common import HERE, WORK, TRAIN, json, save

panel=json.loads((HERE/'panel_ids.json').read_text())
assert len({x['qid'] for x in panel})==len({x['prompt_sha256'] for x in panel})==128
rng=np.random.default_rng(42)
draw=[rng.integers(0,64,size=(10000,64)) for _ in range(2)]
report={}; uncertainty={}; summary=[]
for step in (10,25):
    d=json.loads((HERE/f'step{step}.json').read_text())
    assert len(d['samples'])==128 and [x['qid'] for x in d['samples']]==[x['qid'] for x in panel]
    assert all(0<x['tokens']<=2048 for x in d['samples'])
    stats=[];boots=[]
    for j,f in enumerate(d['folds']):
        if f.get('undefined'):
            raise RuntimeError(f'Undefined norm at {step} fold {j}; report separately')
        source='AB'[j]; assert f['source']==source
        rows=f['rows']; n=np.array([x['tokens'] for x in rows])
        assert [x['qid'] for x in rows]==[x['qid'] for x in panel if x['fold']!=source]
        a,b=(np.array([x[k] for x in rows]) for k in ('M','G'))
        assert np.isfinite(a).all() and np.isfinite(b).all()
        assert abs(f['T']/(f['r']*f['held_grad_norm'])-f['normalized_T'])<1e-10
        assert all(abs(f[k+'_adaptive_move']/f['r']-1)<1e-7 for k in ('M','G'))
        v=dict(M=a.sum()/n.sum(),G=b.sum()/n.sum(),delta=(a-b).sum()/n.sum(),T=f['T'],normalized_T=f['normalized_T'],old_cos=f['old_cos'])
        stats.append(v)
        boots.append((a-b)[draw[j]].sum(1)/n[draw[j]].sum(1))
    avg={k:np.mean([x[k] for x in stats]) for k in stats[0]}
    boot=np.mean(boots,axis=0)
    uncertainty[step]=boot; report[str(step)]={'folds':stats,'mean':avg,'ci95':np.percentile(boot,[2.5,97.5]).tolist()}
    summary.append(avg)
avg={k:np.mean([x[k] for x in summary]) for k in summary[0]}
report['R1']={'mean':avg,'ci95':np.percentile(np.mean(list(uncertainty.values()),axis=0),[2.5,97.5]).tolist()}
save(HERE/'results.json',report)
lines=['# R1 2048 Global Momentum 当前策略跨题回放','',
       '各状态分别生成 128 条回答，源折与留出折各 64 题。表中正差值支持历史动量。每折按实际回答 token 加权，折与检查点等权。','',
       '| 状态 | Momentum 改善 | 当前梯度改善 | 差值及题级配对 95% 区间 | 一阶差 T | 归一化一阶差 |','|---|---:|---:|---:|---:|---:|']
for label,x in report.items():
    d=x['mean'];lo,hi=x['ci95']
    lines.append(f"| {label} | {d['M']:.6f} | {d['G']:.6f} | {d['delta']:+.6f} [{lo:+.6f}, {hi:+.6f}] | {d['T']:+.6f} | {d['normalized_T']:+.6f} |")
lines+=['','按折核对方向与实际步长。M 为历史动量方向，G 为当前源折的裁剪梯度方向。两臂使用原 Momentum 步的全模型半径及相同的解耦衰减。','',
        '| 步 | 源折 → 留出折 | 旧动量与当前梯度余弦 | 一阶差 T | 实际差 Δ | 半径 r | M 实际 FP32 位移 | G 实际 FP32 位移 |',
        '|---:|---|---:|---:|---:|---:|---:|---:|']
for step in (10,25):
    run=json.loads((HERE/f'step{step}.json').read_text())
    for fold,stat in zip(run['folds'],report[str(step)]['folds'],strict=True):
        split='A → B' if fold['source']=='A' else 'B → A'
        lines.append(f"| {step} | {split} | {fold['old_cos']:.5f} | {fold['T']:+.6f} | {stat['delta']:+.6f} | {fold['r']:.8f} | {fold['M_actual_move']:.8f} | {fold['G_actual_move']:.8f} |")
lines+=['','区间以此训练轨迹、源批更新及生成回答为条件。Qwen3 的有限步预测与跨模型一阶次序均待 Qwen3 同口径数据。','',
        '[第 10 步逐题结果](step10.json) · [第 25 步逐题结果](step25.json) · [分折统计](results.json) · [题号和分组](panel_ids.json) · [事前协议](PROTOCOL.md)']
(HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
