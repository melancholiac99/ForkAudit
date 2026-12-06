import gzip
import json
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parent
r=json.loads((D/'results.json').read_text())
lines=['# 随机低维空间如何恢复教师策略？','',
'**最清楚的证据来自固定同一组高斯方向，仅移除学生先验。** 数学状态原始 KL 为 0.9883 nat；64 维高斯修正从学生出发降至 0.0045，从均匀分布出发只能降至 0.9606。WildChat 对应为 0.1129、0.0174 和 1.8428。学生已经提供了有用的状态特异性预测。教师概率集中时，少数候选还解释了绝大部分可修正误差。真实输出头在较分散的 WildChat 上提供了额外收益。','',
'复用两个领域各 32 条轨迹（数学 32 个原始 prompt、WildChat 16 个），每条取原 32 个状态中的 0、8、16、24、31。仅使用缓存 logits。主要指标为最终绝对 KL（nat/状态）及相对于同一原始学生 KL 的总量恢复率；负值表示拟合分布差于原学生。全词表 FP64 Newton，未更新模型权重。每个状态的系数都使用真实教师分布。']
fail=[]
for path in sorted(D.glob('fits_*.jsonl.gz')):
    for line in gzip.open(path,'rt'):
        v=json.loads(line)
        if not v['converged']:
            fail.append({k:v[k] for k in ('i','index','method','prior','k','seed','final','decrement','grad')}|{'file':path.name})
(D/'failures.json').write_text(json.dumps(fail,indent=1))
repro=np.array([v for f in D.glob('reproduction*.json') for v in json.loads(f.read_text()).values()])
lines+=['',f'原有 32 个数学、16 个 WildChat 状态的 7 种基底 × 2 种维度均已复现。相对已归档逐状态最优 KL，重复欧氏初始化的最大绝对误差 {repro[:,0].max():.3g} nat，改用零初始化后的误差 {repro[:,1].max():.3g} nat。']
def pct(x):return f'{100*x:.2f}%'
for g,d in r.items():
    m=d['main']
    lines+=['',f'## {g} · {d["states"]} 个状态','',
        f'原始学生 KL 均值 {d["base"]:.5f} nat。表内为最终绝对 KL / 统一分母恢复率。随机基底的三个种子等权。','',
        '|基底|Prior 16|No-prior 16|Prior 64|No-prior 64|','|---|---:|---:|---:|---:|']
    for method in ('Gaussian','Student','Joint','Math','WildChat'):
        cells=[m[f'{method}/{k}/{pr}'] for k in (16,64) for pr in ('prior','none')]
        lines.append('|'+method+'|'+'|'.join(f'{v["KL"]:.5f} / {pct(v["E"])}' for v in cells)+'|')
    lines+=['','### 精确修正头部','', '|教师 K|教师质量|学生在教师头部质量|Top-K 重合率|剩余 KL|恢复率|','|---:|---:|---:|---:|---:|---:|']
    for k,v in d['topK'].items():
        lines.append(f"|{k}|{pct(v['teacher_mass'])}|{pct(v['student_mass'])}|{pct(v['overlap'])}|{v['KL']:.5f}|{pct(v['E'])}|")
    lines+=['','### 分层与误差来源','',
        '|描述量|低 / 中 / 高三层的状态数|Joint 16 恢复率|Joint 64 恢复率|','|---|---|---|---|']
    for key in ['Hq','Hp','overlap16','teacher_mass16','n95','n99']:
        rr=d['strata'][key]['groups']
        def col(k):return ' / '.join(pct(v['E'][f'Joint/{k}/prior']) if v['n'] else '—' for v in rr)
        lines.append('|'+key+'|'+' / '.join(str(v['n']) for v in rr)+'|'+col(16)+'|'+col(64)+'|')
    def comp(arr):return ', '.join(f'{v:.6f}' for v in arr)
    lines+=['',f"用教师 Top-16 划分时，原始 KL 的三项均值（组间质量、头部内部、尾部内部）为 {comp(d['topK']['16']['baseline_components'])} nat。Joint 64 + Prior 后分别为 {comp(d['fit_components']['Joint/64/prior'][3])}。精确头部修正保留原尾部条件分布；随机拟合也改变尾部，二者的剩余 KL 不必相等。",'',
        '|64 维 + Prior|题级 95% 区间（总量恢复率）|逐状态 P10 / 中位 / P90|平均系数范数|平均最大绝对 logit 修正|','|---|---|---|---:|---:|']
    for method in ('Gaussian','Student','Joint'):
        v=m[f'{method}/64/prior']
        q=v['state_recovery_p10_p25_p50_p75_p90']
        lines.append(f"|{method}|"+' 至 '.join(map(pct,v['ci']))+'|'+' / '.join(pct(q[j]) for j in (0,2,4))+f"|{v['coefficient_norm']:.1f}|{v['max_abs_logit_change_mean']:.2f}|")
    v=d['paired']['Student-Gaussian/64/prior']
    lines+=['',f"Student-head 相对 Gaussian 的配对恢复率差为 {100*v['difference_E']:+.2f} 个百分点，95% 区间 [{100*v['ci'][0]:.2f}, {100*v['ci'][1]:.2f}]。"]
    lines+=['','|独立随机种子|Gaussian 64 Prior|Student-head 64 Prior|Joint-head 64 Prior|','|---:|---:|---:|---:|']
    for seed in (11,22,33):
        lines.append('|'+str(seed)+'|'+'|'.join(pct(d['per_seed'][f'{method}/64/prior/{seed}']['E']) for method in ('Gaussian','Student','Joint'))+'|')
lines+=['','## 收敛、解释与复现','',
    f'扩大实验共 14,080 次拟合。{len(fail)} 次未同时达到梯度与 Newton 减量门槛，全部来自数学 No-prior，100 步时最大的最终 KL 为 {max(v["final"] for v in fail):.6g} nat。主表保留这些实测值，未将它们解释成最优值。即便其最终 KL 全部降为零，它们对任一单种子条件平均 KL 的影响也小于 {sum(v["final"] for v in fail)/160:.2g} nat（跨全部失败项的保守上界）。其余拟合均达到门槛。具体状态见 failures.json。','',
    '数学教师 Top-16 已含 99.0% 的概率质量。在相同学生尾部比例下，只修正这 16 个候选及尾部总量就恢复 99.25% 的 KL。WildChat 的 Top-16 质量为 93.5%，相同修正恢复 88.38%。这直接支持头部误差集中的解释。高熵三分位中 Joint 64 恢复率分别为 98.3% 和 84.3%；低熵层两者均超过 99%。这一分层具有描述性，无法独立分摊熵、候选重合及先验的因果贡献。','',
    '先验的贡献在同状态、同基底上得到直接干预验证。概率集中性由精确头部修正与 KL 分解支持。学生输出头的附加收益具有域差异，64 维时对数学很小、对 WildChat 较明显。真实输出头、特别是教师输出头，并非获得高数学恢复率的必要条件。这些实验没有确立教师分布的内在维数，也无法说明学生如何在没有教师分布时找到对应系数。','',
    'Basri 与 Jacobs 分析低维输出映射表达高概率 token 的能力。本实验考察固定真实状态、学生先验和以全词表教师 KL 为目标的逐状态拟合，结果与头部集中的解释相容。[ICLR 2026 论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d9b42c5f263a3f7486e50b84d6bbc0d3-Abstract-Conference.html)','',
    '使用原 Transformers 环境依次执行 bash launch.sh、python summarize.py、python report.py。Git 中的原始压缩结果分片按文件名后缀顺序拼接即可得到 fits_*.jsonl.gz，使用 archive/sha256.txt 校验。results.json 含全部种子和两种先验的区间、分位数、配对差、分层及 KL 分解。states 文件按 K 存放教师质量、学生质量、overlap、原始 KL 三分量。fits 文件保存每次优化的系数与收敛记录，parts 按 K=1,4,8,16,32,64 排列。来自同一 prompt 的状态整组重抽，区间以当前模型和语料为条件。']
times=[json.loads(f.read_text()) for f in D.glob('time*.json')]
lines.append(f"\n正式拟合四进程用时合计 {sum(v['seconds'] for v in times):.1f} GPU 分配秒，最长进程 {max(v['seconds'] for v in times):.1f} 秒，峰值分配 {max(v['peak_bytes'] for v in times)/2**30:.2f} GiB/卡。包括本阶段读取与统计，不含先前复现及基底生成。")
lines.append('数量加权的解释限制：五个固定位置中，第一个回答位置占数学原始 KL 总量的 77.2%，WildChat 为 10.7%。事后去掉这个位置，64 维 Gaussian + Prior 的总量恢复率分别为 98.08% 和 82.70%；主表仍保留全部位置。')
(D/'REPORT.md').write_text('\n'.join(lines)+'\n')
