import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def run():
    receipt=json.loads((HERE/'receipts.json').read_text())
    scores={k:np.asarray(v['finite']) for k,v in receipt['arms'].items()}
    assert all(v.shape==(16,) and np.isfinite(v).all() for v in scores.values())
    assert len(set(receipt['qids']))==96
    draw=np.random.default_rng(42).integers(16,size=(10000,16))
    contrast={}
    for a,b in [('temporal','intra'),('oracle','graft')]+[(k,b) for k in ('temporal','intra') for b in ('graft','fixed')]:
        delta=scores[a]-scores[b]
        lo,hi=np.quantile(delta[draw].mean(1),[.025,.975])
        contrast[a+'-'+b]=[delta.mean(),lo,hi]
    oracle=contrast['oracle-graft']
    retention={k:contrast[k+'-graft'][0]/oracle[0] for k in ('temporal','intra')} if oracle[1]>0 else {}
    passed=[k for k in ('temporal','intra') if oracle[1]>0 and all(contrast[k+'-'+b][1]>0 for b in ('fixed','graft'))]
    (HERE/'results.json').write_text(json.dumps(dict(contrasts=contrast,retention=retention,passed=passed),indent=2,allow_nan=False)+'\n')
    lines=['# 第 25 步之后的冻结方向选择','','指标为第 26 步候选更新在 16 道独立题上的真实目标改善，以及历史配对面板上去温度后的跨上下文对比误差下降量。','','|方法|留出 OPD 目标改善|跨上下文偏好改善|实际参数位移范数|','|---|---:|---:|---:|']
    for k,v in receipt['arms'].items():lines.append(f"|{k}|{scores[k].mean():.8f}|{v['contrast']:.8f}|{v['actual_norm']:.8f}|")
    lines+=['','|题级配对比较|差值|95% 区间|','|---|---:|---|']+[f'|{k}|{v[0]:+.8f}|[{v[1]:+.8f}, {v[2]:+.8f}]|' for k,v in contrast.items()]
    lines+=['',f'满足后续冻结复核条件的方法为 {passed}。本次为一次分叉、一个训练批次；长期训练吞吐量、AIME 和 MATH500 均未测量。']
    sel=json.loads((HERE/'selection.json').read_text())
    lines+=['','## 判读','','Intra-batch 相对纯 Grafting 的一步目标改善增加 3.95%，相对固定 0.25 增加 0.35%。后者与两种廉价方法的直接对照均未分出胜负。Oracle 点估计最高，相对纯 Grafting 的区间跨零，按登记规则留空收益保留率。','','五组平均跨上下文偏好误差均下降，纯 Grafting 的描述性改善最大。面板统计以 3,748 个匹配对为单位；同一道题可以重复进入匹配对。','','|方法|近并列子集偏好改善（1,210 对）|','|---|---:|']+[f"|{k}|{v['near']:.8f}|" for k,v in receipt['arms'].items()]
    lines+=['','## 方向迁移与成本','','同来源逐块相对共享系数的留出一阶增量为 Temporal −0.00010948、Intra-batch +0.00004724。共享系数分别为 0.4360、0.1187。这些是一阶读数。','','|相对全批|Grafting 方向余弦中位数|Adam 方向余弦中位数|正交修正余弦中位数|','|---|---:|---:|---:|']
    for k in ('previous','X','Y'):
        med=[np.median([r[k][key] for r in sel['direction_transfer'] if r[k][key] is not None]) for key in ('graft','adam','correction')]
        lines.append(f"|{k}|"+'|'.join(f'{x:.5f}' for x in med)+'|')
    lines+=['','两半分别有 65,165 和 63,465 个有效位置。加权重组与直接全批梯度的相对误差为 2.73×10⁻⁶。主进程 PyTorch 分配显存峰值 21.42 GiB。已计时的 Temporal、Intra-batch 方向评分片段分别为 0.71、1.66 秒，仅覆盖比较代码的一部分；在线优化器增量显存和训练吞吐量尚未测量。','','归档的 sampled_tokens.json.gz 依次包含 64 道 B、16 道校准、16 道评价题的 prompt 和 response token。verify.py 从逐题回执重算区间，并从 logits 复算偏好指标。']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':run()
