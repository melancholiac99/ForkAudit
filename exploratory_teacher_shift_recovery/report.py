from pathlib import Path
import json
D=Path(__file__).resolve().parent
r=json.loads((D/'results.json').read_text());m=r['matrix']; kinds=['P0','P1','P2','P3']
groups=['Self','Zero','Paraphrase','Math','Simple','Code','WildChat','Empty-original','Empty-native','Global','Changed-prefix']
def table(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+['| '+' | '.join(row)+' |' for row in rows])
def fmt(x):return f'{x:.3f}'
def ci(v,key):return f"{fmt(v[key])} [{fmt(v['ci'][0])}, {fmt(v['ci'][1])}]"
parts=['# 同一推理前缀上的 RL 教师变化能否跨输入移植？',
'''**结论。** 在人工通用推理前缀上，WildChat 和论文空模板分别恢复了 23.2% 和 13.2% 的师生 KL 差距，低于留一前缀的全局平均 delta（42.9%）。在反思前缀上分别为 12.2%、3.2% 和 32.8%。两种来源在两类人工前缀上相对全局的配对差均低于零。真实数学 CoT 下，WildChat 和论文空模板分别达到 55.3% 和 46.2%，全局为 −14.6%。这些对比支持前缀和输入类型共同影响局部可替代性。按本轮推进条件，暂缓直接移植路线。''',
'## 恢复矩阵',
'''每个单元格为 E_agg 及按目标题配对、整题重抽 10,000 次的 95% 百分位区间。1 表示完全恢复，0 表示没有缩小差距，负值表示比 RL 前教师偏离更远。区间以本次固定锚点、配对和模型为条件。''',
table(['来源','P0 空','P1 通用推理','P2 通用反思','P3 真实 CoT'],[[g]+[ci(m[g+'/'+k],'E') if g+'/'+k in m else '—' for k in kinds] for g in groups]),
'![教师变化恢复矩阵](recovery.png)',
'### 对应 KL（每状态平均，nat）',
table(['来源','P0','P1','P2','P3'],[['原始 KL']+[fmt(m['Self/'+k]['mean_base']) for k in kinds]]+[[g]+[fmt(m[g+'/'+k]['mean_transfer']) if g+'/'+k in m else '—' for k in kinds] for g in groups]),
'''先在同一目标状态内对两个来源取均值，再对目标状态汇总 KL，最后计算恢复率。每类原始 KL、移植 KL、实际恢复的 KL 总量、近零分母计数和区间均见 [results.json](results.json)。Self 在每个状态恢复 1，Zero 为 0。单样本选中位置的 logits 与原生最后位置接口逐元素一致，log-prob 与 logit 两种移植方式的最大误差为 7.11×10⁻¹⁵。''',
'## 输入和前缀各起多大作用？',
'''P0 上，换成其他 DAPO 题仍恢复 66.0%，编码任务恢复 44.6%，论文空模板只恢复 9.2%。同域 DAPO 锚点同时保留了解题及回答格式指令，这个比较包含输入格式与任务内容两方面。P2 上其他数学题恢复 70.2%，显著超过全局对照。P1 上同一组数学题仅恢复 27.2%，低于全局。某一种前缀上的结果不能推广为所有状态的共同规律。''',
'''固定问题、改换同类且长度相近的人工前缀时，P1 和 P2 的恢复分别为 −15.0% 和 11.0%。在 P1 上保留相同前缀、改换 WildChat 问题比这个控制高 38.2 个恢复百分点；在 P2 上该差仅 1.2 个点，区间跨零。这里前缀语义与 token 位置也随配对改变。''',
table(['配对恢复差（1 = 100 个恢复百分点）','P0','P1','P2','P3'],[[label]+[ci(r['paired_contrasts'][label+'/'+k],'diff') if label+'/'+k in r['paired_contrasts'] else '—' for k in kinds] for label in ['WildChat-Global','Code-Global','Empty-original-Global','Math-Global','Empty-original-Empty-native','WildChat-Changed-prefix']]),
'### 真实推理随深度的变化',
table(['来源','32 tokens','128','512','1,024'],[[g]+[fmt(r['P3_by_depth'][g][str(d)]['E']) for d in [32,128,512,1024]] for g in groups if g in r['P3_by_depth']]),
'''只有最后一档少一题（31/32）。真实 CoT 完整保留目标问题已生成的 token，其中可能重述条件，也可能与替换输入矛盾。WildChat 在 512 token 时恢复 68.9%，到 1,024 token 为 65.1%。这一结果支持相同长前缀携带有用状态信息，但无法区分题意泄入、长度效应或不同条件化输入的作用；没有测量任务准确率。''',
'### 初始差距与锚点异质性',
'''以下为低/中/高原始 KL 三档的恢复率；切点按各类前缀的唯一目标状态分别固定。全组、逐锚点分布及逐题分布保存在数据文件中。''',
table(['来源','P0 低/中/高','P1 低/中/高','P2 低/中/高','P3 低/中/高'],[[g]+[' / '.join(fmt(r['by_kl'][g+'/'+k][str(i)]['E']) for i in range(3)) for k in kinds] for g in ['Math','Code','WildChat','Empty-original','Global']]),
table(['各锚点 E 的中位数 [最小, 最大]']+kinds,[[g]+[f"{v[2]:.3f} [{v[0]:.3f}, {v[4]:.3f}]" for k in kinds for v in [r['anchor_percentiles'][g+'/'+k]]] for g in ['Math','Simple','Code','WildChat']]),
'''每题每类固定抽两个独立锚点，因此逐锚点统计可能基于不同目标题，适宜描述异质性。''',
'## 数据、模板与成本',
'''32 道 DAPO 留出题均与此前分桶校准及诊断的 64 题无交集。独立来源有 16 道其他数学题、8 道简单题、8 道编程题和 16 条 WildChat 非数学消息。为避免未经语义核验的双语或含图改写，预先省略了可选的 Paraphrase 行。P0/P1/P2/P3 分别有 32/256/256/127 个目标状态。温度 1，BF16 前向，FP64 计算 KL，全词表。P1/P2 的全局向量只用独立来源，并留出当前完整前缀；P0 留出空前缀；P3 直接使用独立人工前缀库的整体均值。''',
'''论文空模板对应 [151646, 151644, 151648, 198]，原生空 User 模板为 [151646, 151644, 151645, 151648, 198]。额外的 151645 是 Assistant；两者都以真正的换行 198 结尾。见 [Figure 12 来源、官方仓库与数据准备](SOURCES.md)。''',
'''没有找到覆盖这些留出题所需深度的既有轨迹。初始模型按预先固定的批次每题只生成一次。单张 A800 40 GB 上生成阶段约 30 秒，正式诊断含加载和 smoke 约 32 秒，诊断峰值分配约 9.18 GiB。''',
'''[方案](PROTOCOL.md) · [固定选择规则](DECISIONS.md) · [权重及 tokenizer 校验](models.json) · [输入、token 与配对](inputs.json) · [真实前缀](real_prefixes.json) · [逐状态](states.jsonl.gz) · [逐题](by_question.json) · [逐锚点](by_anchor.json) · [汇总与区间](results.json) · [数值核验](smoke.json) · [资源记录](runtime.json)'''
]
(D/'REPORT.md').write_text('\n\n'.join(parts)+'\n')
