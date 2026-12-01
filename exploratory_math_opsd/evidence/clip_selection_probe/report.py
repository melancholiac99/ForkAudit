"""Build the three-question report from verified numeric artifacts."""
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
r=json.loads((HERE/'results.json').read_text())
a=json.loads((HERE/'attribution.json').read_text())
assert set(a)==set(r)=={'0','25','50','75','100','200'}
ks=list(r)
S=['# OPSD 截断集合的 Near/Far 梯度画像','',
   '事后探索。原固定探针按数值题号取前 100 题，每个检查点均为同样的 84,647 个回答位置。预算指原始排斥在截断集合内的负向 L1 总量。','',
   '## 1. 排斥预算集中在哪里？','',
   '六个检查点的 Near（q/p < 2）均占总预算的一半以上。B 和 R@200 的 Near 都是数量少数；R@25 的 Near 同时是数量和预算的多数。按预算加权，教师和学生给选中词的概率中位数在 R@25 达到 0.557、0.383。理论单词峰值描述上界，实际预算由整片概率区域共同贡献。下表的 q、p 中位数分别计算。','',
   '|检查点|Near 词数占比|Near 预算|Far 预算|精确 r_eq|q 中位数|p 中位数|','|---|---:|---:|---:|---:|---:|---:|']
def name(k):return 'B' if k=='0' else 'R@'+k
for k in ks:
    v=r[k];g=v['groups'];w=v['weighted_quantiles']
    S.append(f"|{name(k)}|{g['near']['fraction']:.1%}|{g['near']['budget_share']:.1%}|{g['far']['budget_share']:.1%}|{v['r_eq']:.3f}|{w['q']['p50']:.3f}|{w['p']['p50']:.3f}|")
S+=['','到第 25 步，当前截断项中仅 56.2% 的「题目、位置、token」三元组也在 B 的集合里。与此同时，既有诊断的动态集合余弦由 −0.408 变为 +0.157，固定初始集合时也由 −0.408 变为 +0.299。截断对象更换与方向变号同时出现；固定集合本身也有方向变化。','',
    '以下各图使用同一组概率分箱，各面板统一色标，颜色为该检查点总次数或总力度的份额。','',
    '![截断频次](frequency.png)','![排斥力度](force.png)','![对数比分布](ratio_force.png)','![预算份额](budget.png)','',
    '## 2. 两类截断如何重构偏好？','',
    '先分清两种作用。原排斥分量只是在同一个 A 下把 g_G 拆成 Near、Far；完整截断效应衡量把正常教师监督改成截断后，整个负梯度相对 Exact FKL 的改变。表中对所有位置等权取有符号均值（组缺席的贡献为零），采用温度缩放 logit 坐标。','',
    '|检查点|原 Near 排斥 Δ集中度|原 Far 排斥 Δ集中度|Near 排斥 Δ教师 margin|Far 排斥 Δ教师 margin|完整 Near 截断 Δ熵|完整 Far 截断 Δ熵|',
    '|---|---:|---:|---:|---:|---:|---:|']
for k in ks:
    v=a[k]
    keys=('rep_near.concentration','rep_far.concentration','rep_near.margin','rep_far.margin','clip_near.entropy','clip_far.entropy')
    S.append('|'+name(k)+'| '+' | '.join(f"{v[key]['mean']:+.5f}" for key in keys)+' |')
S+=['','从 R@25 到 R@200，Near 排斥的平均局部作用一直是降低学生集中度、削弱教师首选相对最强竞争词的优势。Far 排斥平均提高集中度，在这些检查点也削弱教师首选 margin。以 R@100 为例，Near 预算的 62.3% 落在师生共同首选上，Far 为 16.2%。这一差异解释了为什么同为排斥，两组作用的对象不同。','',
    '|固定 A₀ 非空位置|实测 C(p_U₀)|完整 R 的局部导数|完整 Near 截断效应|完整 Far 截断效应|Near 原排斥分量|Far 原排斥分量|','|---|---:|---:|---:|---:|---:|---:|']
for k in ks:
    keys=('audit.fixed_Cp','R.fixed_Cp','clip_near.fixed_Cp','clip_far.fixed_Cp','rep_near.fixed_Cp','rep_far.fixed_Cp')
    S.append('|'+name(k)+'| '+' | '.join(f"{a[k][key]['mean']:+.5f}" for key in keys)+' |')
S+=['',f"以上固定集合共有 {a['0']['audit.fixed_Cp']['n']:,} 个位置。固定 U₀ 上学生集中度在训练早期下降；快照上的局部导数与历史变化分列。实际 LoRA 参数共享、优化器和训练前缀变化均未进入这一阶分解。",'',
    '## 3. 是否值得做下一轮训练？','',
    '值得把 Near-only 与 Far-only 作为一对训练干预来检验。依据有两条：六个检查点上预算分配始终不均，且训练后的 Near、Far 原排斥分量对集中度的平均方向相反。力度混杂也很大。以 R@200 为例，原梯度、仅截 Near、仅截 Far 的逐位置 L1 范数总和分别为 5,316、22,546、9,182；后两者与原梯度的平均余弦分别为 0.620、0.703。只截 Near 会恢复 Far 的教师监督，未来观察到的准确率差不能直接归给 Near 排斥的价值。本轮止于诊断。','',
    '![完整目标的梯度规模及方向](gradients.png)','',
    '### 复核与数据','',
    '原方案逐位置校验预算与各向量恒等式，容差 2e−12。追加归因的全部可加性残差最大值为 '+f"{max(v['max_additivity_error'] for v in a.values()):.3g}。独立随机张量上的中心差分检验覆盖四种全词表导数和固定 U₀ 导数。BF16 前向、FP64 诊断；实际加载适配器逐张量核对。新增导数复用了教师和 B 隐状态，并按研究者授权在同一批前缀上补算五个缺失的学生前向。",'',
    '- results.json：原四项诊断、四类位置、Near/Far 联合 top-1 身份、词数与力度、五档 q/p 预算、四种目标与恢复项。位置覆盖率以 84,647 为分母；余弦均值排除零范数。研究对象是固定 100 题，不作总体显著性推断。',
    '- attribution.json：全位置的有符号和、绝对和、均值、符号占比及分位数（0/10/25/50/75/90/99/100）。固定条件指标只用 A₀ 非空位置。clip 为完整截断效应，方向与恢复监督项相反；rep 为原排斥分量。bin0–4 依次对应 [1,1.5)、[1.5,2)、[2,5)、[5,20)、[20,∞)。每档同时保存完整修正的 L1、L2 和两种口径的方向导数。',
    '- tokens-*.npz：每个截断项的题号、位置、token ID、p/q、对数比、逐元素 KL、力度和名次。weighted_cdf.npz：对相同 log-ratio 合并力度后的精确阶梯 CDF，r_eq 取累计预算首次达到 50% 的 q/p。',
    '- questions-*.jsonl.gz、derivative_questions.jsonl.gz：逐题聚合；inputs-*.json：题目、适配器及输入哈希。运行 probe.py 四个 lane 后执行 summarize.py；基座及适配器追加归因使用 run_supplement.py，最后执行 summarize_supplement.py 和 report.py。']
# Independent passes must agree before release.
for k in ks:
    for new,old in [('R.concentration','R_concentration'),('full.margin','full_margin'),
                    ('rep_near.concentration','near_concentration'),('rep_far.margin','far_margin')]:
        assert abs(a[k][new]['mean']-r[k]['all'][old]['mean'])<2e-12,(k,new)
    assert abs(a[k]['clip_near_norm.l1']['sum']-r[k]['all']['deltaN_L1']['total'])<1e-8
    assert a[k]['audit.fixed_Cp']['n']==a['0']['audit.fixed_Cp']['n']
    assert len(r[k]['ratio_bins'])==5
S+=['','五档原排斥预算占比（%）。完整修正范数和分桶导数见 attribution.json。','',
    '|检查点|[1,1.5)|[1.5,2)|[2,5)|[5,20)|≥20|','|---|---:|---:|---:|---:|---:|']
for k in ks:
    S.append('|'+name(k)+'|'+'|'.join(f"{b['share']*100:.2f}" for b in r[k]['ratio_bins'])+'|')
S+=['','固定集合复核使用历史 8 位置 BF16 输出层分块，逐位置核对 B 的截断元素数。动态诊断使用 24 位置分块，B 的非空集合为 24,118 个；历史 A₀ 有 24,120 个。固定 U₀ 导数使用后者，保留动态更新方向。重建方法见 fixed_mask.py；先运行该脚本，再对 changed.json 列出的题目用 --align-fixed 更新。']
assert a['0']['audit.fixed_Cp']['n']==24120
(HERE/'REPORT.md').write_text('\n'.join(S)+'\n')
