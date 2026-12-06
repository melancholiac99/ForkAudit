import json
from pathlib import Path
from collections import Counter
import numpy as np
from run import D,GROUPS,DEPTHS

def main():
    result=json.loads((D/'results.json').read_text())
    audit=json.loads((D/'audit.json').read_text())
    labels={'Self':'DAPO','Simple':'简单数学','Code':'Code','WildChat':'WildChat','Empty-original':'原版空模板','manual':'人工前缀全局'}
    lines=['# 独立生成能否触发 RL 教师策略变化？','','## 轨迹内容与长度','',
        '从每个输入自身开始采样。每组 32 条；DAPO 有 32 道题，简单数学和 Code 各有 8 个提示，WildChat 有 16 个提示，空模板只有一种输入。长度含实际采样到的 EOS。重复覆盖率计算轨迹中至少属于一处重复 8-gram 的 token 比例，再按轨迹取均值。','',
        '|输入|平均长度|P10 / P50 / P90|自然结束|重复覆盖率|','|---|---:|---:|---:|---:|']
    for g,s in result['groups'].items():
        q=s['length']['quantiles']
        lines.append(f"|{labels[g]}|{s['length']['mean']:.1f}|{q[1]:.0f} / {q[3]:.0f} / {q[5]:.0f}|{s['eos']}/32|{s['repetition8_coverage']['mean']:.1%}|")
    a=[r for r in audit if r['group']=='Empty-original']
    mm=[r for r in a if r['tags']==['math_attempt']]
    frac=sum(r['tokens'] for r in mm)/sum(r['tokens'] for r in a)
    lines+=['',f'空模板中有 10/32 条自行提出数学或数值算法问题并尝试求解，全部用满 2048 token，占该组全部生成 token 的 {frac:.1%}。例 #11 研究 x⁵=5ˣ 的其他实根，#26 推导极限；#31 尝试解释相互矛盾的题设。其余含 17 条询问用户或提供泛泛帮助、1 条尝试理解残缺题面、4 条其他输出（含技术文档、写作和领导力建议）。#24 提到折扣但只请用户补充信息，归入询问类。这一分类识别求解尝试，未验证数学正确性。','',
    'WildChat 的 32 条中，2 条直接回答模型身份，2 条推敲同一个语言类比谜语，28 条推敲非数学任务，如游戏设计、工具推荐、写作或电影情节。抽查可见明显失调，例如 #14 将设备复位逐渐写成机械安装；#18 输出成串井号。空模板 #16 突然切换语言。文本表现出思考或生成很长均不足以确认推理有效。简单数学固定样例为短计算，Code 中既有完整算法说明也有触顶的实现。全部原文见各组 JSON，非英语或重复本身未用作语义失败标签。','',
    '## 固定深度的局部分布变化','','在已生成 d 个 token 后对下一个位置打分。表列存活条数、KL(T1‖T0)、KL(T0‖T1)、实际下一个 token 的平均 log-ratio，以及 T1 对 T0 Top-16 次序产生至少一处严格逆序的比例。2048 为右删失，下一 token 未采样。详见 states_*.json 的 token ID、16 维 delta 与逐条统计。','',
    '|组|深度|存活|FKL|RKL|采样 log-ratio|重排|','|---|---:|---:|---:|---:|---:|---:|']
    for g,s in result['groups'].items():
        for dep,r in s['depths'].items():
            def val(k):
                return '—' if not r[k] else f"{r[k]['mean']:.4f}"
            lines.append(f"|{labels[g]}|{dep}|{r['live']}|{val('fkl')}|{val('rkl')}|{val('sampled_lr')}|{val('rerank')}|")
    lines+=['','## 独立数学状态上的平均 delta 移植','','每个可用来源轨迹先等权平均其存活深度，再等权平均轨迹。数学来源排除当前题。人工来源复算上轮 P3 的 48 个独立输入 × 17 个提示前缀的平均。下表为 1 − Σ移植KL / Σ原始KL。区间按 32 道目标题配对重抽 10,000 次，条件于此次来源库；深度构成和输入来源都可能影响差异。','',
    '|目标深度|人工前缀|数学真实|空模板真实|WildChat 真实|','|---|---:|---:|---:|---:|']
    for d,r in result['transfer'].items():
        lines.append('|'+('合并' if d=='0' else d)+'|'+'|'.join(f"{r[k]['E']:.1%}" for k in ('manual','Self','Empty-original','WildChat'))+'|')
    for k,v in result['transfer']['0'].items():
        lines.append(f"\n{labels[k]}恢复率 {v['E']:.1%}，95% 区间 [{v['ci'][0]:.1%}, {v['ci'][1]:.1%}]；相对人工全局的配对差 {100*v['difference_vs_manual']:+.1f} 个百分点 [{100*v['diff_ci'][0]:.1f}, {100*v['diff_ci'][1]:.1f}]。")
    lines+=['','## 复现与限制','','生成使用 run.py 与 launch.py，计分使用 score.py，人工前缀全局向量由 score.py manual 产生，随后运行 measure.sh、audit.py、report.py。两模型沿用上级 models.json 的权重和 tokenizer 哈希；生成 BF16，概率统计 FP64。每组 JSON 含全部原始输入及生成 IDs、文本、终止原因；audit.json 保存两组 64 条逐条人工分类与片段。examples.json 以固定下标索引五组原文。随机种子、来源分配与截尾规则见 PROTOCOL.md。仅在预先指定的五个深度测量。输入便利样本、单模型对、相同输入的重复抽样和长前缀存活选择限制外推。']
    lines[2:2]=['空模板可以自行引出数学推理，且这种行为高度集中在长轨迹。11 条空模板触顶轨迹中 10 条自拟数学或算法问题，另 1 条撰写应用文档。WildChat 主要引出非数学推敲。在 512-token 深度，DAPO、空模板、WildChat 的平均 FKL 分别为 0.553、0.082、0.126 nat。各类输入都暴露了 RL 前后的局部变化，但没有观察到一致的深度曲线。Top-16 任意逆序指标在全部存活快照上饱和，无法区分变化强弱。','',
        '在相同的独立数学状态上，三种真实来源的平均 delta 均优于人工来源，支持前缀分布失配是上轮全局对照较差的部分原因。但真实空模板的绝对恢复率约为零，三种真实来源的绝对区间均包含零。此前共享数学 CoT 的 67.5% 属于在相同前缀上的逐状态移植，和本轮跨状态平均移植衡量不同。自发出题为学习效果提供了候选解释；本实验只测量冻结教师分布，无法判断这些状态有多少蒸馏价值。','']
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    examples={g:[dict(file=g+'.json',index=i) for i in [0,10,20,30]] for g in GROUPS}
    (D/'examples.json').write_text(json.dumps(examples,indent=1))
if __name__=='__main__':
    main()
