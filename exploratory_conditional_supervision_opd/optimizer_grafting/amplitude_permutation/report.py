"""Paired question results conditional on three fixed coordinate permutations."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_text())

def report():
    summary={}
    lines=['# 保留符号的张量内幅度置换','','固定同一块的更新长度、坐标符号、零值位置和非零幅度分布。每个检查点取三个预先固定的独立置换。在相同 32 道题上计算真实更新的完整 A 冻结目标。','','|步|Grafting|Adam|置换均值|Grafting 减置换 [配对 95% 区间]|两半差值|','|---|---:|---:|---:|---|---|']
    for step in (1,25):
        geo=read(f'geometry{step}.json')
        finite=read(f'finite{step}.json')
        arms=finite['arms']
        perm=np.array([arms[str(seed)]['gains'] for seed in (20261210,20261211,20261212)])
        graft=np.array(arms['graft']['gains'])
        delta=graft-perm.mean(0)
        byfold=[delta[[finite['qids'].index(q) for q in ids]] for ids in finite['folds']]
        rng=np.random.default_rng(42)
        draws=sum(rng.choice(d,(10000,len(d))).sum(1) for d in byfold)/len(delta)
        ci=np.quantile(draws,[.025,.975])
        bins=np.array(geo['bins'])
        _,yy,zz,yz,eg,ea,pg,pa=bins.T
        def div(x,y):return np.divide(x,y,out=np.zeros_like(x),where=y!=0).tolist()
        first=np.sum([b['actual'] for b in geo['blocks'].values()],0)
        expected=np.sum([b['expected'] for b in geo['blocks'].values()],0)
        summary[str(step)]=dict(finite_means={k:np.mean(a['gains']) for k,a in arms.items()},
              graft_minus_permuted=delta.mean(),question_interval=ci.tolist(),
              fold_gains=[d.mean() for d in byfold],graft_slopes=first.tolist(),
              shuffled_expected_slopes=expected.tolist(),bin_count=bins[:,0].tolist(),
              bin_signed_signal=yz.tolist(),bin_noise=(.5*(yy+zz)-yz).tolist(),
              bin_reliability=div(2*yz,yy+zz),bin_cosine=div(yz,np.sqrt(yy*zz)),
              graft_energy_share=(eg/eg.sum()).tolist(),adam_energy_share=(ea/ea.sum()).tolist(),
              bin_projection_difference=(pg-pa).tolist())
        lines.append(f"|{step}|{graft.mean():.7f}|{np.mean(arms['adam']['gains']):.7f}|{perm.mean():.7f}|{delta.mean():+.7f} [{ci[0]:+.7f}, {ci[1]:+.7f}]|"+', '.join(f'{d.mean():+.7f}' for d in byfold)+'|')
    lines+=['','区间条件于这批问题和三个置换。第 1 步的幅度来自训练梯度，第 25 步来自梯度动量。分桶按张量内非零坐标幅度从小到大排列，最后一项为零坐标。完整逐块一阶投影和解析置换期望见 geometry 文件。']
    lines+=['','|步|真实幅度一阶投影|置换期望一阶投影|最高十分位预算 Graft / Adam|两折可靠性 最低 / 最高十分位|','|---|---:|---:|---:|---:|']
    for k,v in summary.items():
        lines.append(f"|{k}|{np.mean(v['graft_slopes']):.7f}|{np.mean(v['shuffled_expected_slopes']):.7f}|{v['graft_energy_share'][9]:.2%} / {v['adam_energy_share'][9]:.2%}|{v['bin_reliability'][0]:.3f} / {v['bin_reliability'][9]:.3f}|")
    lines+=['','能量为平方范数，包含每块的真实自适应步长。可靠性为两折梯度内积的两倍除以两折平方范数之和。分桶在每个张量内确定，再按能量汇总；该统计量依赖固定题集，可能受坐标尺度和异常题目影响。真实幅度优于置换表明保留幅度与坐标的对应关系对一步迁移有用；这一干预同时打乱了张量内的行、列及其他尺度结构。']
    (HERE/'results.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':report()
