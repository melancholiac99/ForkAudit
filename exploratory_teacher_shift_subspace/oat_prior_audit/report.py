import collections
import json
from pathlib import Path
D=Path(__file__).resolve().parent
r=json.loads((D/'results.json').read_text())
align=json.loads((D/'alignment.json').read_text())
lines=['# Oat-Zero 与 R1-Distill 作为同一 JustRL 教师的先验','',
'目标分布、R1 存档轨迹、目标切点和三个纯高斯基底固定，只替换先验及该先验所需的原生模板。结果衡量逐状态使用真实教师分布优化系数后的表达能力。','',
'## 模型与对齐','',
'使用 sail/Qwen2.5-Math-1.5B-Oat-Zero，权重的官方 SHA-256 为 52c28c6bfbece78cb3e32267a338f89feb29eb8fa36a54f13b8c30c5aefa609c。该分支基于 Qwen2.5-Math-1.5B，经 Dr. DRPO 后训练。按作者模板将原 user 内容放入 Qwen-Math 对话，并以原生 assistant 换行开始，不额外添加 DeepSeek 的思考起始符；随后附上原始生成前缀的文本。[固定版本模型卡](https://huggingface.co/sail/Qwen2.5-Math-1.5B-Oat-Zero/blob/a98e477854071157a450e57dd45fd0684b6fa38a/README.md)','',
'两边模型输出宽度均为 151936，普通 BPE 的 151643 个 byte-level token 逐个验证相同。其余 293 列含特殊和未分配 ID，例如 151644 在 DeepSeek 是 User，在 Oat 是 im_start。主分析先对非普通列作 logsumexp 合并为一个 OTHER 事件，保留这部分概率质量，不能区分其中的语义；OTHER 的修正系数行固定为零。另在普通词表上条件化并独立重拟合。两份分析均按普通词元身份截取上轮基底，对照 R1 也重新拟合。','',
'## 样本','']
for g in ['Math','WildChat']:
    err=collections.Counter(p['reason'] for x in align[g] for p in x['positions'] if 'ids' not in p)
    lines.append(f"- {g}：主要位置纳入 {r[g]['primary']['n']}/128，首位置 {r[g]['start']['n']}/32。排除原因及数量 {dict(err)}。仅保留能以 Oat 原生编码精确往返的相同前缀文本；完整补充位置清单见 alignment.json.gz。")
for sec,title in [('primary','主要结果（排除起始位置）'),('start','起始位置')]:
    lines+=['',f'## {title}','']
    for g in ['Math','WildChat']:
        s=r[g][sec]
        lines += [f'### {g}','','绝对 KL 为平均每状态 KL(JustRL ‖ 拟合分布)，nat。括号为相对于同一 R1 初始 KL 的总量恢复率。','',
                  '|先验|初始 KL|4 维|8 维|16 维|64 维|','|---|---:|---:|---:|---:|---:|']
        a=s['aggregate']
        for m in ['R1','Oat']:
            cells=[f"{a[m+str(k)]['KL']:.5f} ({a[m+str(k)]['E_common']:.1%})" for k in (4,8,16,64)]
            lines.append('|'+m+'|'+f"{a[m+'4']['initial']:.5f}"+'|'+'|'.join(cells)+'|')
        for k in [16,64]:
            v=a['Oat'+str(k)]
            lines.append(f"\n{k} 维 Oat 相对于自身初始 KL 的恢复率为 {v['E_own']:.2%}。与 R1 的最终绝对 KL 配对差（Oat − R1）为 {v['paired_KL_diff']:+.5f} [{v['paired_ci'][0]:+.5f}, {v['paired_ci'][1]:+.5f}] nat。")
        mass=s['excluded_mass']
        lines.append('\nOTHER 的平均原始概率质量：'+', '.join(f"{m} {x['mean']:.2%}" for m,x in mass.items())+'。')
        lines.append('\n仅普通词元的敏感性分析（绝对 KL，R1 / Oat）：'+', '.join(f"{k} 维 {s['ordinary']['R1'+str(k)]['KL']:.5f} / {s['ordinary']['Oat'+str(k)]['KL']:.5f}" for k in (4,8,16,64))+'。')
        lines.append('')
lines+=['## 数值检查与限制','']
for g in r:
    n=len(r[g]['failures'])
    bound=max(v['failure_KL_bound'] for sec in ('primary','start') for v in r[g][sec]['aggregate'].values())
    lines.append(f"- {g}：两种事件口径合计 {n} 个单状态拟合未达 100 步内双收敛门槛。保留末次值。主口径任一表格单元因未收敛所能获得的最大额外 KL 改善不超过 {bound:.5f} nat（将对应失败项的终值全部降为零）。")
lines+=['','本实验是一个跨分支、两领域的单先验对照。上轮的原生全词表 KL 与本轮共用事件口径的 KL 可能不同。题级区间固定模型、轨迹和基底，以 10000 次配对重抽估计。两先验共享目标题与生成前缀，但所有轨迹来自 R1；Oat 的原生模板对 WildChat 也使用模型卡的数学 system 指令。模板、训练语料、后训练方法、访问状态的选择都与模型分支同时变化。不能把组间差完全归因于谱系，也不能从拥有真实教师的系数拟合推断 OPD 收益。','',
'复现用此前 Transformers 环境，校验本地权重后运行 bash launch.sh、python summarize_oat.py、python report.py。fits 文件存有逐种子逐状态的初末 KL 及收敛结果，results.json 同时给出各组自身分母与共同分母、绝对 KL、配对区间与种子结果。']
lines[2:2]=['**独立后训练的 Oat 也能接受低维修正，但其可达到的绝对精度明显低于 R1。** 非起始位置 16 维时，Oat 自身初始 KL 分别下降 77.8%（数学）和 63.2%（WildChat）。然而，以相同目标题和相同事件口径比较，Oat 比 R1 多留下 0.1722 和 0.3220 nat；到 64 维差距仍为正。数学 64 维时 Oat 消除了自身差距的 94.1%，WildChat 则仅 80.3%，后者拟合后的绝对 KL 仍高于未经修正的 R1。仅比较普通词元也保留这一差别。结果支持部分跨分支可修正性，并显示先验与状态的兼容程度值得继续研究。','']
(D/'REPORT.md').write_text('\n'.join(lines)+'\n')
