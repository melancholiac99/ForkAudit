"""Produce a fixed report and hashes for the compact, replayable evidence."""
import gzip
import json
import platform
import numpy as np
import torch
from panel import ARMS,HERE,VOL,OLD,read,save,digest,stable,STUDENT,TEACHER


def fmt(x):
    return f"{x['mean']:+.5f} [{x['ci'][0]:+.5f}, {x['ci'][1]:+.5f}]"


def text_token(s):
    return '`'+s.replace('\n','\\n').replace('|','\\|').replace('`','\\`')+'`'


def main():
    s=read(HERE/'results.json');manifest=read(HERE/'manifest.json');d=read(VOL/'design.json')
    ref=[json.loads(l) for l in gzip.decompress((HERE/'reversals.jsonl.gz').read_bytes()).splitlines()]
    sites=[json.loads(l) for l in gzip.decompress((HERE/'sites.jsonl.gz').read_bytes()).splitlines()]
    lines=['# 自然高概率候选上的跨词表补偿','',
        f"教师 Phi-3.5-mini-instruct，学生 R1-Distill-Qwen-1.5B。从 32 道既有 Base DAPO 留出题的已存长轨迹取前 768 个学生 token，{manifest['counts']['unencodable_trajectory']} 条整段未通过原生编码核验。"
        f"扫描 {manifest['counts']['states']:,} 个位置。每项 Base 概率至少 5%，两候选赔率最多 2:1，至少一项在 Phi 中分成多个 token。"
        f"通过学生和原生两词表检查的状态-候选对有 {manifest['counts']['eligible_state_pairs']:,} 个。"
        f"跨题重复的 {s['identities']} 种候选共产生 {s['sites']:,} 次上下文与候选对评分，来自 {len({(r['q'],r['pos']) for r in sites}):,} 个不同前缀。"
        f"其中 {s['single_eligible']:,} 个位置满足绝对残差至少 log(1.5)。",'',
        f"在 {s['selected']} 种候选上，可在两个不同问题中找到所需修正方向相反的上下文，覆盖 {s['questions']} 题和 {s['question_dyads']} 个题对。"
        f"每种候选保留一对 Base log-odds 最接近的上下文。两端 Base 排序一致的有 {s['subsets']['base_same_order']} 种，教师自身排序反转的有 {s['subsets']['teacher_ranking_reverses']} 种，任一候选含汉字的有 {s['subsets']['any_han']} 种。"
        '评分目标是同一可解码文本在两个词表各自原生路径上的条件概率差。所选位置没有数学步骤正确性标注。','',
        '在相同候选需要向相反方向修正时，Strict 在三批中分别使 30、54、51 种候选的两端均靠近教师，Mismatch 对应为 28、29、31 种。'
        '三批连续误差改善的区间均跨零。没有一种候选在三批 Strict 更新中都实现双向改善。'
        '两个独立批次的 Strict 在双向计数上领先 Mismatch，但按题配对的优势区间仍跨零。'
        '当前一步更新未确立能稳定复现的自然偏好补偿，也未识别出可重复受益于额外错位反馈的组。','',
        '## 实际等参数位移的一步结果','',
        '方向为学生候选 log-odds 向 Phi 靠近。连续改善为更新前的绝对误差减去更新后绝对误差，单位 nats，两个上下文等权、再按候选身份等权。区间为固定该更新批的题目端点重抽样 95% 区间。','',
        '|更新批|每臂查询数¹|监督|两处都靠近|两处都远离|两个上下文的 margin 同向移动|连续改善 [95% 区间]|扣除全局温度后的两处都靠近|',
        '|---|---:|---|---:|---:|---:|---:|---:|']
    for batch in s['batches']:
        i=batch['index'];n=sum(v['per_arm'] for v in manifest['train'][i])
        for arm,v in batch['arms'].items():
            m=v['main'];lines.append(f"|{i}|{n if arm!='Combined' else 2*n}|{arm}|{m['both_n']}/{m['n']}|{m['away_n']}/{m['n']}|{v['same_direction_n']}/{m['n']}|{fmt(m['gain'])}|{v['temp']['both_n']}/{m['n']}|")
    lines+=['','¹ 每个更新批为 4 条不重叠 Base 轨迹，Strict 与 Mismatch 等查询数，Combined 合并所有查询。各自从零 AdamW 状态开始，逐批将实际参数位移与该批 Strict 对齐。批 0 为原实验。','',
        '|更新批|Strict 减 Mismatch 连续改善|Combined 减 Strict 连续改善|原批 Strict 未双向改善组，Combined 减 Strict|','|---|---:|---:|---:|']
    for batch in s['batches']:
        p=batch['paired'];sub=batch['original_strict_fail']
        lines.append(f"|{batch['index']}|{fmt(p['Strict minus Mismatch']['gain'])}|{fmt(p['Combined minus Strict']['gain'])}|{fmt(sub['gain']) if sub['gain'] else '无样本'}（{sub['n']} 种）|")
    lines+=['','原批筛出未双向改善的组，因此该组批 0 的差值仅作描述。批 1、2 使用独立更新数据。','',
        '## 候选类型及复核','',
        '|子集|身份数|Strict 两端均改善（批 0 / 1 / 2）|Strict 连续改善（同序，nats）|','|---|---:|---|---|']
    for k,title in [('original64','最初的 64 种中满足反转'),('within_1.25','两端 Base 赔率均 ≤ 1.25'),('base_same_order','两端 Base 排序相同'),('both_options_mismatch','两端各两个候选均错位'),('any_han','至少一个候选含汉字'),('no_han','两个候选均无汉字')]:
        if not s['subsets'][k]:continue
        vals=[b['arms']['Strict']['subsets'][k] for b in s['batches']]
        ns=' / '.join(str(x['both_n']) for x in vals);deltas=' / '.join(f"{x['gain']['mean']:+.5f}" for x in vals)
        lines.append(f"|{title}|{s['subsets'][k]}|{ns}|{deltas}|")
    lines+=['','以下例子按候选文本哈希从每个可用类别取一例，均以 a 相对 b 表示。r 是 Phi margin 减 Base margin。','',
       '|候选 a / b|正残差处的学生上文末尾|负残差处的学生上文末尾|两处 r|','|---|---|---|---:|']
    for group in sorted(s['groups']):
        r=min((r for r in ref if r['group']==group),key=lambda r:stable(r['a'],r['b']))
        vals=[sites[r[k]]['teacher']-sites[r[k]]['base'] for k in ['positive','negative']]
        lines.append(f"|{text_token(r['a'])} / {text_token(r['b'])}|{text_token(r['h_positive'])}|{text_token(r['h_negative'])}|{vals[0]:+.2f} / {vals[1]:+.2f}|")
    lines+=['','按题成对抽样会保留重复使用同一题的相关性，区间没有纳入更换教师、种子或面板的变异。两处都靠近说明学生在同一词对上的相对概率随上下文向两个不同方向移动。自然续写来自解题轨迹，其中也包括标点、措辞、语言切换等选择。','',
        '所有满足残差幅度的站点、原 64 种子集、额外步幅校正和训练元数据见 results.json、sites.jsonl.gz、reversals.jsonl.gz 和 manifest.json。']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    old=read(HERE.parent/'compensation'/'provenance.json')
    assert all(digest(OLD/f)==h for f,h in old['scores'].items())
    verified=read(VOL/'input_checks.json')
    assert all(old['sources'][name]==value for name,value in verified.items())
    save(HERE/'provenance.json',dict(verified_local_inputs=verified,original_displacement_receipts=old['scores'],parent_commit='fc5e4c7944f1028aa00910f122159dc78da7ce56',
         physical_device='GPU 2 (CUDA_VISIBLE_DEVICES=2, logical cuda:0)',python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,seed=42,
         models={k:v for k,v in old['sources'].items() if 'safetensors' in k},
         sources=manifest['source'],code={p.name:digest(p) for p in HERE.glob('*.py')},
         raw={f:digest(VOL/f) for f in ['design.json','phi.json','batch0.json','batch1.json','batch2.json']},
         evidence={p.name:digest(p) for p in [HERE/'sites.jsonl.gz',HERE/'reversals.jsonl.gz',HERE/'results.json']}))


if __name__=='__main__':
    main()
