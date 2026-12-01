import json
from pathlib import Path

folder=Path(__file__).resolve().parent
data=json.loads((folder/'results.json').read_text())
report=folder/'REPORT.md'
marker='\n## 全词表重算结果'
text=report.read_text().split(marker)[0]+marker+'\n'
text+=f"\n前向后端 {data['backend']}。各检查点与原始归档 |A| 不同的位置数为 {data['cardinality_disagreements_vs_original']}。\n"
def show(x):
    return '未定义' if x is None else f'{x:.6g}'
for step in ('0','100','200'):
    text+=f'\n### Step {step}\n\n'
    text+='|位置|位置数|Σ L1(U)|Σ L2(U)|Σ L1(G)|Σ L2(G)|Σ L1(A)|A/U|A/G|A/R|cos(U,G)|cos(U,R)|cos(G,R)|cos(R,R+A)|\n'
    text+='|'+'---|'*14+'\n'
    for subset,v in data[step].items():
        keys=('positions','U_l1','U_l2','G_l1','G_l2','A_l1','A_l1_over_U','A_l1_over_G','A_l1_over_R',
              'UG_cos_mean','UR_cos_mean','GR_cos_mean','augmented_cos_mean')
        text+='|'+subset+'|'+'|'.join(show(v[k]) for k in keys)+'|\n'
text+='\n每个余弦单独排除零范数位置。分母计数及相邻检查点范数总量的相对变化见 results.json。\n'
report.write_text(text)

import numpy as np
from diagnose import CACHE, NAMES, STEPS, SUBSETS
from archived import ORIGINAL

arch=json.loads((folder/'archived.json').read_text())
for k in (100,200):
    expected=arch[str(k)]['group_L1_nonempty_and_multi']
    observed=[data[str(k)][s]['G_l1'] for s in ('nonempty','multi')]
    if data['backend']=='cuda':
        np.testing.assert_allclose(observed,expected,rtol=1e-10,atol=1e-9)
paths=sorted(CACHE.glob('[0-9]*.npz'),key=lambda p:int(p.stem))
assert len(paths)==1500
rows=[]
diff=[]
for p in paths:
    with np.load(p) as z:
        rows.append(z['sums'])
        diff.append(z['size_disagreements'])
np.savez_compressed(folder/'per_question.npz', task=np.array([int(p.stem) for p in paths]),
    steps=STEPS,subsets=SUBSETS,metrics=NAMES,totals=np.stack(rows),size_disagreements=np.stack(diff))
text+='\n### 梯度预算与方向\n\n|检查点|全体 A/R (L1)|多 token 位置 A/R (L1)|多 token 位置新增前后余弦|全体 G/U (L1)|非空位置 G/U (L1)|\n|---|---:|---:|---:|---:|---:|\n'
for k in STEPS:
    a,m,n=[data[str(k)][s] for s in ('all','multi','nonempty')]
    text+=f"|{k}|{a['A_l1_over_R']:.2%}|{m['A_l1_over_R']:.2%}|{m['augmented_cos_mean']:.4f}|{a['G_l1']/a['U_l1']:.4f}|{n['G_l1']/n['U_l1']:.4f}|\n"
report.write_text(text)
report.write_text(text+'\n在约十分之一的多 token 位置上，A 内拟合有实际干预空间。到 R@200，其 L1 总量已达到这些位置上原 R 梯度的量级。非空位置上，U 内拟合与组间排斥在初始 B 下平均方向相抵，在训练后平均余弦接近零。观察到的梯度大小和夹角不能辨认准确率收益来自哪一项。\n')
