"""Render the measured statistics without filling missing estimates."""
from design import HERE, read, save
from analyze import summary
import numpy as np


def estimate(x):
    return f"{x['mean']:+.5f} [{x['ci'][0]:+.5f}, {x['ci'][1]:+.5f}]"


def main():
    s=read(HERE/'results.json'); manifest=read(HERE/'design_manifest.json')
    p=read(HERE/'pairs.json')
    count=sum(row['Strict'] for row in manifest['train_counts'])
    lines=['# 严格对齐监督能否改善留出的跨词表错位偏好？','',
        f"Phi-3.5-mini-instruct → R1-Distill-Qwen-1.5B。在同一冻结 Base 上做可丢弃的全参数一步更新。"
        f"原 DAPO 首批四条 Base 轨迹贡献 {count} 个严格 1:1 单元和 {count} 个最小错位单元。"
        f"独立的 {manifest['heldout_questions']} 道 MATH500 题贡献 {len(p)} 对错位候选。"
        '本次选出的所有训练错位单元恰好都含一个学生 token，教师在同一文本区间使用多个 token。'
        '三组从同一参数和零 AdamW 状态出发。Combined 使用两组全部监督，查询数是单组的两倍。','',
        '自然续写上 Strict 的平均改善接近零，Mismatch 和 Combined 的误差增大。严格位置监督在分子／分母的固定词对上产生了小幅跨位置改善，扣除单一全局温度变化后仍可见。'
        '该结果支持在这套模板上存在补偿，对广泛自然续写的补偿尚无明确证据。','',
        '## 留出偏好变化','',
        '每个候选对共享前缀，一个是原 Base 实际生成的片段，另一个选自其他题的已存续写。'
        '两者在当前上下文均为不可进一步分割的错位片段，学生 token 数和教师 token 数分别匹配。'
        '指标是教师与学生候选对数概率差之间的绝对误差，从 Base 到更新后减少了多少。单位 nats，正值为靠近教师。'
        f"更新前的题级平均误差为 {s['base_error']['mean']:.4f} nats。"
        '每题等权，括号内为按题配对 bootstrap 的 95% 区间，固定该更新批。','',
        '|监督来源|原始步幅改善|等位移范数改善|等范数改善题数|原始参数位移 L2|匹配后 L2|',
        '|---|---:|---:|---:|---:|---:|']
    for arm,a in s['arms'].items():
        m=a['matched'];n=s['norms'][arm]
        lines.append(f"|{arm}|{estimate(a['raw'])}|{estimate(m)}|{m['positive']}/{m['questions']}|"
                     f"{n['displacement']:.7f}|{n['matched_displacement']:.7f}|")
    lines+=['','|配对差值|原始步幅，nats|等位移范数，nats|','|---|---:|---:|']
    for contrast,x in s['paired']['raw'].items():
        lines.append(f"|{contrast}|{estimate(x)}|{estimate(s['paired']['matched'][contrast])}|")
    lines+=['','## 方向与候选难度','',
           '按教师相对 Base 要求提高或降低实际文本的相对概率分层。温度校正对每道题使用其他题拟合的单一乘数，'
           '扣除更新对 Base 候选对数概率差的整体缩放后重算原指标。','',
           '|读数，等位移范数|候选对 / 题数|Strict|Mismatch|Combined|','|---|---:|---:|---:|---:|']
    for key,name in [('raise_observed','教师要求提高'),('lower_observed','教师要求降低'),('base_within_10_to_1','Base 比值在 10:1 以内'),('temperature_adjusted','扣除全局温度变化')]:
        if key not in s['by_direction']['Strict']:continue
        vals=[s['by_direction'][arm][key] for arm in s['arms']]
        lines.append(f"|{name}|{vals[0].get('pairs',len(p))} / {vals[0]['questions']}|"+'|'.join(estimate(v) for v in vals)+'|')
    lines+=['','只有 '+str(sum(abs(r['base'])<=2.302585092994046 for r in p))+' 对在 Base 下的概率比小于等于 10:1。该子集的经验区间不能说明在接近并列的候选中是否有效。']
    role=read(HERE/'roles.json')
    lines+=['','## 分子／分母的反向上下文探针','',
        '自然片段中 Phi 在 '+str(sum(r['teacher']>0 for r in p))+'/'+str(len(p))+' 对偏向实际生成文本。另读已有的 39 题探针，每题分别问分子和分母，两种用词的正确角色相反。'
        '复用完全相同的三个位移向量，计算等范数结果。该补充为人工固定句式。','',
        '|监督来源|两候选 log-odds 误差改善，nats|同题两个方向都改善|','|---|---:|---:|']
    for arm,r in role['summary'].items():
        lines.append(f"|{arm}|{estimate(r)}|{r['both']}/{r['questions']}|")
    rows=role['rows']
    ids=np.array([r['qid'] for r in rows])
    q,b=[np.array([r[k] for r in rows]) for k in ('teacher','base')]
    gains={}
    calibrated={}
    for arm in s['arms']:
        v=np.array([r[arm] for r in rows]);adjust=v.copy()
        for qid in np.unique(ids):
            other=ids!=qid
            slope=(b[other]@(v[other]-b[other]))/(b[other]@b[other])
            adjust[~other]-=slope*b[~other]
        gains[arm]=abs(q-b)-abs(q-v)
        calibrated[arm]=summary(abs(q-b)-abs(q-adjust),ids)
    comparisons={a+' minus '+b_:summary(gains[a]-gains[b_],ids)
                 for a,b_ in [('Strict','Mismatch'),('Combined','Strict')]}
    save(HERE/'role_checks.json',dict(temperature_adjusted=calibrated,paired=comparisons))
    lines+=['','在这套模板上，扣除由其余题拟合的全局温度变化后，Strict / Mismatch / Combined 的误差改善分别为 '+
        '、'.join(estimate(calibrated[arm]) for arm in s['arms'])+' nats。这是读到补充探针后进行的全局置信度敏感性检查。',
        '', '在原始角色读数上，Strict 减 Mismatch 为 '+estimate(comparisons['Strict minus Mismatch'])+
        ' nats，Combined 减 Strict 为 '+estimate(comparisons['Combined minus Strict'])+' nats。']
    lines+=['','## 实现与适用范围','',
        '监督使用原生路径上的一个教师片段分数和对应 Base 分数，Strict、Mismatch 采用相同固定系数规则。'
        'Strict 仅表示监督来源是严格位置；文献中的共享词表 KL 会读取额外的教师候选信息。'
        '先结合梯度再做 Combined 的 AdamW 首步，等范数时缩放真实 FP32 参数位移，匹配容差为 0.1%。'
        '教师与 Base/更新模型均用 FP32，模型原文件只读。','',
        '部分替换候选在当前句子中不自然。这个面板测教师对文本的相对偏好，不带数学正确性标签。'
        '区间只反映留出题的变异，未覆盖换更新批、换种子或长期训练的变异。'
        '三个对照、逐对结果、梯度范数和校验信息见 results.json、pairs.json、training_scores.json 和 validation.json。']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
