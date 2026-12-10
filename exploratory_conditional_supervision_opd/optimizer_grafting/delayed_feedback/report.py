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
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':run()
