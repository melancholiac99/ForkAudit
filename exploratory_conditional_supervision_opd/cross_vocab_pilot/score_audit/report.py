"""Render the audit from saved paired scores and independently verified receipts."""
from shared import *

def pct(s):
    return f"{s['mean']:.1%} [{s['ci'][0]:.1%}, {s['ci'][1]:.1%}]"

def gap(s):
    return f"{s['mean']:+.2f} [{s['ci'][0]:+.2f}, {s['ci'][1]:+.2f}]"

def main():
    stats=read(HERE/'results.json')
    panels=stats['panels']
    replay=read(HERE/'replay_results.json')
    precision=read(HERE/'precision_results.json')
    archive=read(HERE/'archive_results.json')
    extra=read(HERE/'supplement_results.json')
    neutral=read(HERE/'matched_neutral.json')
    inv=read(HERE/'boundary_inventory.json')
    lines=['# 跨词表片段反馈能分清数学正误吗？','',
        'Phi 在可机械核验的小整数算术上给出了明确的正误信号。困难负例来自真实模型错答时，'
        '评分表现依赖解题前缀。现有结果没有确立错位会普遍削弱反馈，也没有提供按错位标签提高训练权重的依据。','',
        '## 原始轨迹与评分复核','',
        f"固定提交的 12 个关键文件已逐一比对 Git blob。重新解码和判分了 {archive['regraded']} 条已存作答。"
        'Base、Direct、Functional、Phi 分别答对 17、18、17、21 题。用原始逐 token NLL 重新聚合，'
        f"上一轮错位减一致的 Functional 相对优势为 {archive['interaction']:+.8f} nats/片段，与旧报告一致。",'',
        '从原始 DAPO 消息、学生回复 ID 和抽样种子重建两个训练组的全部 1,024 个查询，'
        '核对了每个片段的字符/双方 token 边界、类型、长度、所属轨迹和抽样顺序。按原批形独立前向，'
        f"保存的 log q 与复算值平均绝对差 {replay['q_original_batch']['mean_abs']:.2g}，"
        f"最大 {replay['q_original_batch']['max_abs']:.2g} nats。"
        f"首步的 128 个学生分数最大绝对差 {replay['first_p']['max_abs']:.2g}；"
        f"全部 d 的算术残差最大 {replay['feedback']['max_abs']:.2g}。后续各步只保留最终权重，无法逐步复算 log p。",'',
        f"BF16 下改用整轨迹前向时，教师分数平均绝对差 {replay['q_full']['mean_abs']:.4f}、"
        f"最大 {replay['q_full']['max_abs']:.3f} nats。首步固定 64 个查询，同一改批形操作在 BF16 / FP32 下的平均差分别为 "
        f"{precision['bf16_reshaping']['mean_abs']:.5f} / {precision['fp32_reshaping']['mean_abs']:.5f}。"
        '所以主面板把等长的正确与错误路径放进同一批前向。','',
        '## 正确片段与错误片段的区分','',
        '主面板复用冻结 Phi 和原始 Base。每对只改变一个合法片段，共享题文和全部左侧文本。正确、错误路径在各自词表内等长。'
        '先在题内平均，再在题间平均。胜率为给正确片段更高分的比例，平局半分；方括号为按题重抽样 10,000 次的 95% 区间。'
        'd 的比较量为两候选的 log q 差减去两候选的 log p 差，衡量教师相对学生是否更支持正确选择。','',
        '|样本|问题 / 对数|Phi 胜率|Base 胜率|d 胜率|平均 log q 差 [区间]，nats|平均 d 差 [区间]，nats|',
        '|---|---:|---|---|---|---|---|']
    for key,name in [('arith_counterfactual','官方解答及 pilot 轨迹内的算术'),('historical_arith_counterfactual','历史长预算轨迹内的算术'),
                     ('observed_answer','实际出现的错误整数答案，中性前缀'),('format','末位近邻整数，中性答案格式')]:
        row=panels[key]['all'];s=row['scores']
        lines.append(f"|{name}|{row['questions']} / {row['pairs']}|{pct(s['q']['win'])}|{pct(s['p']['win'])}|"
                     f"{pct(s['d']['win'])}|{gap(s['q']['gap'])}|{gap(s['d']['gap'])}|")
    lines+=['','算术面板中的上下文来自已有文本，负例是经精确算术核对的末位改写，例如将已知乘法结果的最后一个数字改错。'
            '这些题上 Base 自身也全选对，d 胜率反映教师往往把正确与错误之间的分数差进一步拉大。全对时经验 bootstrap 区间退化，'
            '不能推广成总体零错误。既有错答面板从 50 道出现过错误整数答案的题中，保留满足同宽度和分块要求的 28 道；'
            '一次比较覆盖两个答案不同的数字，使用相同的简短答案前缀。缺答和最终错误之前的所有步骤均未自动贴错标签。','',
            '## 错位效应','',
            '|同题、同整数和同错误选项，311 题|Phi 胜率|Base 胜率|d 胜率|Phi 平均分差 [区间]，nats|',
            '|---|---|---|---|---|']
    for k,name in [('aligned','边界一致'),('mismatch','边界错位'),('within_question_difference','错位减一致')]:
        s=panels['format'][k]['scores']
        lines.append(f"|{name}|{pct(s['q']['win'])}|{pct(s['p']['win'])}|{pct(s['d']['win'])}|{gap(s['q']['gap'])}|")
    fmt=stats['format_detail']
    natural=panels['historical_arith_counterfactual']['within_question_difference']
    lines+=['',f"共 {fmt['counts']['identical_decisive_prefix']} 题在决定性数字之前的文本完全相同。"
            '这一对照改变数字后面的标点或换行。教师胜率随错位上升，但正确减错误的平均 log q 分差略降；'
            f"后者分解为截至决定性数字 {fmt['decisive_and_suffix_mean'][0]:+.4f}、随后格式 "
            f"{fmt['decisive_and_suffix_mean'][1]:+.4f} nats。不能由此推出错位能改善数学判断。",'',
            f"历史算术面板有 {natural['n']} 道题同时含两个类型。Phi 在两类上都全选对。"
            f"同题比较的 d 胜率差为 {pct(natural['scores']['d']['win'])}，不同片段难度可能不同。"
            '真实错答面板只有一道题同时覆盖两类，无法估计可靠的同题错位效应。','',
            '## 词内边界与原推理前缀（探索性补充）','',
            f"原训练的 146 次错位查询中，Direct 和 Functional 分别有 {inv['Direct-1']['inside_letters']}、"
            f"{inv['Functional-1']['inside_letters']} 次在连续字母内部发生错位。主数字面板的错位全部触及空白或符号。"
            '为检验词内错位，又从 39 篇既有官方解答各取两条分数，逐题交换需要辨认的是分子还是分母。'
            '同一对数字在 singular 的 numerator/denominator 上发生词内错位，在 plural 写法上边界一致。'
            '两方向标签等频。单复数和句式随词形共同变化。','',
            '|补充样本|题 / 对|Phi 胜率|Base 胜率|d 胜率|Phi 平均分差，nats|','|---|---:|---|---|---|---|']
    for k,name in [('aligned','分数角色，复数一致'),('mismatch','分数角色，单数词内错位'),('gold_history','真实错答作负例，官方推导前缀'),
                   ('wrong_history','同类负例，实际错答推导前缀')]:
        if k not in extra['panels']:continue
        row=extra['panels'][k];s=row['scores']
        lines.append(f"|{name}|{row['questions']} / {row['pairs']}|{pct(s['q']['win'])}|{pct(s['p']['win'])}|{pct(s['d']['win'])}|{gap(s['q']['gap'])}|")
    x=extra['panels']['role_interaction']
    lines+=['',f"词内错位减一致，Phi 的胜率差为 {pct(x['q']['win'])}，d 的胜率差为 {pct(x['d']['win'])}。"
            '这个词对和句式不能代表训练轨迹中的全部词内错位。','']
    for k,name in [('gold_history','官方推导'),('wrong_history','实际错误推导')]:
        if k in neutral['panels']:
            t=neutral['panels'][k]
            lines.append(f"在能恢复{name}的同批 {t['questions']} 题 / {t['pairs']} 对上，重新以相同精度评分的中性前缀 Phi 胜率为 "
                         f"{pct(t['neutral']['q']['win'])}，加入该完整前缀的胜率变化为 {pct(t['difference']['q']['win'])}。")
    lines+=['','补充面板使用 '+('CPU FP32' if extra['device']=='cpu' else 'GPU FP32')+'。允许已有推导自然包含答案线索。'
            '原错答完整前缀须满足 2048-token 长度限制和分块要求，留下的样本很少。','',
            '## 实验判断','',
            '当前评分确实携带一部分可用于蒸馏的局部数学信息。在有可核验局部约束的算术上，教师给正确项的相对支持通常比学生更强。'
            '对困难的模型真实错答，仅靠一个中性前缀的片段分数没有显示稳定优势。错位标签同时覆盖标点、空白与数学用词，'
            '不能单凭该标签判断监督是否有价值。本轮维持对 Functional 的不确定判断，优先找自然推理中有明确局部错误的同前缀分支；'
            '现有证据不足以支持普遍提高错位片段比例。','',
            '主结果见 results.json 与 pairs.jsonl.gz，探索性补充见 supplement_results.json 和 matched_neutral.json。'
            '原始重建及可复算输入保存于数据盘 score-audit 子目录。']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
