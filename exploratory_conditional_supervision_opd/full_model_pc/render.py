"""Render frozen means and paired intervals from archived question scores."""
import json
from pathlib import Path

import numpy as np
from summarize import analyze

HERE=Path(__file__).resolve().parent
NAMES={'zero':'不更新','halfP':'半步 P','halfA':'半步 A','P':'完整 P',
       'PC':'半步 P＋剩余校正','PO':'半步 P＋原始误差校正','AC':'半步 A＋剩余校正',
       'AA':'两次普通半步 A','fullPC':'完整 P＋半步剩余校正','fullPO':'完整 P＋半步原始误差校正',
       'virtual':'预测半步 P，在起点构造校正','C/1.0':'直接 C（两批合并）','A/1.0':'直接 A（两批合并）'}


def tables():
    lines=['## 真实有限步结果','',
           '各列为测试题平均改善量，正值优于对应检查点。MSE 为去温度近并列候选 log-odds 误差。A/F 为固定旧策略裁剪目标。参数距离使用全参数欧氏范数。','']
    for stage in ('Base','A25'):
        out=analyze(stage)
        lines.extend([f'### {stage}','','| 方法 | MSE 改善 | A 改善 | F 改善 | 净位移 | 累计路程 |',
                      '|---|---:|---:|---:|---:|---:|'])
        for k in dict.fromkeys([*NAMES,out['reference'],*[v for s in out['selection'].values() for v in s.values() if v]]):
            r=out['arms'][k]
            lines.append(f"| {NAMES.get(k,k)} | "+' | '.join(f'{v:+.6f}' for v in r['mean'])+f" | {r['net']:.6f} | {r['path']:.6f} |")
        lines+=['','| 对照 | 半步 P＋校正相对该对照的 MSE 差值 | 配对题级 95% 区间 |',
                '|---|---:|---:|']
        for k in dict.fromkeys(['C/1.0','AC','AA','PO','virtual',out['reference'],out['selection']['A']['eligible']]):
            if k is None:
                continue
            d,lo,hi=out['arms'][k]['paired_pc']
            lines.append(f'| {NAMES.get(k,k)} | {d:+.6f} | [{lo:+.6f}, {hi:+.6f}] |')
        lines.extend(['',f"校准 A 目标参照为 {out['reference']}。A 步长选择 {out['selection']['A']}；C 步长选择 {out['selection']['C']}。eligible 为通过校准 A/F 保留门槛的最优步长，free 为单独按 MSE 选择。主比较门槛通过情况为 {out['passes']}。",''])
    lines+=['## 净位移对照','','固定为各检查点半步 P＋校正的净范数，重新前向；完整路径长度见上表。','',
            '| 检查点 | 方法 | 净位移 | MSE 改善 | A 改善 | F 改善 | 半步 P＋C 减该方法的 MSE 差值与 95% 区间 |','|---|---|---:|---:|---:|---:|---|']
    for stage in ('Base','A25'):
        net=json.loads((HERE/(stage+'_net.json')).read_text())
        for k,item in net.items():
            vals=np.array(item['values'])
            x=vals.mean(0)
            paired=np.array(net['PC']['values'])[:,0]-vals[:,0]
            ids=np.random.default_rng(42).integers(0,24,(10000,24))
            lo,hi=np.quantile(paired[ids].mean(1),[.025,.975])
            lines.append(f"| {stage} | {NAMES[k]} | {item['norm']:.6f} | "+' | '.join(f'{v:+.6f}' for v in x)+f' | {paired.mean():+.6f} [{lo:+.6f}, {hi:+.6f}] |')
    lines+=['','## 相同主干反传预算','','三组各使用 24 题次反传，相同的提示和前缀 token。三步法走 1/4、1/4、1/2 个参考步长。','','| 检查点 | 方法 | MSE 改善 | A 改善 | F 改善 | 半步 P＋C 减该方法的 MSE 差值与 95% 区间 |','|---|---|---:|---:|---:|---|']
    for stage in ('Base','A25'):
        pc=np.array(json.loads((HERE/(stage+'_test.json')).read_text())['test']['PC']['values'])[:,0]
        draws=np.random.default_rng(42).integers(0,24,(10000,24))
        for kind,item in json.loads((HERE/(stage+'_work.json')).read_text()).items():
            vals=np.array(item['values'])
            diff=pc-vals[:,0]
            lo,hi=np.quantile(diff[draws].mean(1),[.025,.975])
            lines.append(f"| {stage} | 三步 {kind} | "+' | '.join(f'{v:+.6f}' for v in vals.mean(0))+f" | {diff.mean():+.6f} [{lo:+.6f}, {hi:+.6f}] |")
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    (HERE/'TABLES.md').write_text(tables())
