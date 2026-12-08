import gzip
import json
from pathlib import Path

import numpy as np

from common import HERE,ROOT,TRAIN,data,design,save

ARMS=('Base','BPM','Mass','Strict')


def main():
    train,questions=data()
    names=[r['unique_id'] for r in questions]
    stats={}; by_arm={}; evidence=[]
    for arm in ARMS:
        rows=design.read(ROOT/arm/'graded.json')
        assert [r['id'] for r in rows]==names
        by_arm[arm]=np.array([r['correct'] for r in rows],dtype=float)
        stats[arm]=dict(n=len(rows),correct=int(by_arm[arm].sum()),accuracy=by_arm[arm].mean(),
                        length=np.mean([r['length'] for r in rows]),missing=sum(r['missing'] for r in rows),
                        caps=sum(r['length']==2048 for r in rows))
        evidence.extend(dict(arm=arm,**r) for r in rows)
    indices=np.random.default_rng(42).integers(0,len(names),size=(10000,len(names)))
    contrasts={}
    for a,b in [('BPM','Base'),('Mass','Base'),('Strict','Base'),('Mass','BPM')]:
        d=by_arm[a]-by_arm[b]
        contrasts[f'{a}-{b}']=dict(difference=d.mean(),ci=np.quantile(d[indices].mean(1),[.025,.975]).tolist(),
                                   wins=int((d>0).sum()),losses=int((d<0).sum()))
    logs={}
    for arm in ARMS[1:]:
        rows=[]
        for n in range(1,51):
            row=design.read(ROOT/arm/f'step-{n:02d}.json')
            batch=design.read(ROOT/'engine'/(row['rollout_key']+'.out.json'))
            assert [r['id'] for r in batch['rows']]==[r['extra_info']['index'] for r in train[(n-1)*64:n*64]]
            assert row['step']==n and row['arm']==arm and row['trained_rows']>0
            assert sum(r['length'] for r in batch['rows'])==row['generated_tokens']
            rows.append(row)
        logs[arm]=rows
        model=ROOT/arm/'weights.xor'
        assert design.sha(model)==design.read(model.with_suffix('.json'))['sha256']
    dg=design.read(ROOT/'BPM/paired.json')
    result=dict(arms=stats,contrasts=contrasts,paired_first_step=dg,steps=logs,
                train_hash=design.sha(TRAIN),eval_hash=design.sha(design.MATH))
    save(HERE/'results.json',result)
    with (HERE/'questions.jsonl.gz').open('wb') as f:
        with gzip.GzipFile(fileobj=f,mode='wb',mtime=0) as c:
            for r in evidence:c.write((json.dumps(r,ensure_ascii=False)+'\n').encode())
    lines=['# 跨词表 BPM 与等总量 Mass 正式对照','',
           'Qwen3-8B（非思考模板）教 Phi-3.5-mini-instruct。三组各从相同初态运行 50 个全参数 AdamW 更新，每步 64 道去重 DAPO 题、每题一条本策略采样轨迹、上限 2048 token。评测为曾用于发现的 32 道题之外的 468 道 MATH500，贪心、上限 2048。',
           '', '| 组别 | 正确 / 468 | 准确率 | 平均长度 | 无可提取答案 |','|---|---:|---:|---:|---:|']
    for arm,v in stats.items():
        lines.append(f"| {arm} | {v['correct']} | {v['accuracy']:.2%} | {v['length']:.1f} | {v['missing']} |")
    lines+=['','| 配对比较 | 差值（百分点） | 题级 95% 区间 | 多答对 / 少答对 |','|---|---:|---:|---:|']
    for label,v in contrasts.items():
        lines.append(f"| {label} | {100*v['difference']:+.2f} | [{100*v['ci'][0]:+.2f}, {100*v['ci'][1]:+.2f}] | {v['wins']} / {v['losses']} |")
    lines+=['','## 首批配对梯度','']
    for k in ('local_logit_relative','local_head_relative','per_response_param_relative','batch_param_relative','adamw_relative'):
        lines.append(f"- {k} = {dg[k]:.6g}")
    lines+=['','问题抽样区间固定单个训练种子。预定的收益保留判据要求 BPM 相对 Base 的配对区间下界超过 0，且 Mass 相对 BPM 的配对区间下界高于 −2 个百分点。',
            '', '完整映射与 Mass 均使用同一个上游 scatter/chain 目标、精确尾部、停符桥、空白屏蔽和 JSD。Mass 在一对一内容位置先将共享候选概率总和按直接匹配概率分配，然后执行共同的跨 token 修正。Strict 使用严格位置、学生选定的共享 Top-16 和条件反向 KL。', '',
            '[方法决策](DECISIONS.md) · [逐题结果](questions.jsonl.gz) · [逐步记录及配对梯度](results.json)']
    base_gain=contrasts['BPM-Base']['ci'][0]>0
    retained=contrasts['Mass-BPM']['ci'][0]>-.02
    if not base_gain:
        verdict='该种子下 BPM 相对 Base 的题级区间未建立正收益，因而无法判定有效学习收益的保留。'
    elif retained:
        verdict='该种子下 BPM 相对 Base 的正收益成立，Mass 达到预定的两点非劣界。'
    else:
        verdict='该种子下 BPM 相对 Base 的正收益成立，Mass 未达到预定的两点非劣界。'
    lines.insert(lines.index('## 首批配对梯度'),verdict+'\n')
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
