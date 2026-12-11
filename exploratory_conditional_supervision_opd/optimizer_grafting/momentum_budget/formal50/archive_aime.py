"""Verify and summarize the completed formal trajectory's 24 AIME shards."""
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
root = Path(sys.argv[1])
ref = json.loads((out.parents[1]/'training/intermediate_aime/per_question.json').read_text())
years = ('aime24','aime25')
receipts = {}
table = []
stats = []

for step in (10,25,50):
    weight_files = []
    gains = {'graft':[], 'adam50':[]}
    totals = []
    for year in years:
        seen = set()
        counts = [0]*30
        for lane in range(4):
            shard = root/'evaluation'/str(step)/year/f'{lane}.jsonl.gz'
            receipt = json.loads(shard.with_suffix('.receipt.json').read_text())
            assert hashlib.sha256(shard.read_bytes()).hexdigest() == receipt['sha256']
            assert Path(receipt['model']) == root/'export'/str(step)
            weight_files.append(receipt['weight_files'])
            receipts[f'{step}/{year}/{lane}'] = receipt
            with gzip.open(shard, 'rt') as stream:
                rows = list(map(json.loads,stream))
            assert len(rows) == receipt['rows'] == 12*len(range(lane,30,4))
            for row in rows:
                q, sample = row['question'], row['sample']
                assert 0 <= q < 30 and q%4 == lane and 0 <= sample < 12
                assert (q,sample) not in seen and row['seed'] == 1001+q
                seen.add((q,sample))
                assert hashlib.sha256(json.dumps(row['prompt_ids']).encode()).hexdigest() == ref['prompt_sha256'][year][q]
                assert type(row['correct']) is bool and row['budget_accuracy']['38912'] == row['correct']
                counts[q] += int(row['correct'])
        assert len(seen) == 360
        graft = ref['correct'][year][f'G{step}']
        adam = ref['correct'][year]['Adam50']
        for q in range(30):
            table.append([step,year,q,12,counts[q],graft[q],adam[q]])
        totals.append([sum(counts),sum(graft),sum(adam)])
        for arm, hits in [('graft',graft),('adam50',adam)]:
            gains[arm].append((np.array(counts)-hits)*100/12)
    assert all(w == weight_files[0] for w in weight_files)
    rng = np.random.default_rng(20261211)
    draws = rng.integers(30,size=(2,10000,30))
    paired = {}
    for arm, diffs in gains.items():
        boot = np.mean([diffs[i][draws[i]].mean(axis=1) for i in range(2)],axis=0)
        paired[arm] = [float(np.mean(diffs)), *np.percentile(boot,[2.5,97.5]).tolist()]
    stats.append(dict(step=step,correct_by_year=totals,macro_percent=(np.sum(totals,axis=0)/720*100).tolist(),paired_pp=paired))
assert len({r['grader_sha256'] for r in receipts.values()})==1

def save(name,data):
    (out/name).write_text(json.dumps(data,indent=2)+'\n')

save('aime_receipts.json',receipts)
save('aime_summary.json',dict(years=years,arms=['momentum','graft','adam50'],steps=stats))
with (out/'aime_per_question.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow(['step','year','question_index','samples','momentum_correct','graft_same_step_correct','adam_step50_correct'])
    writer.writerows(table)
lines=['# Global Momentum 正式轨迹 AIME 长评测','',
       '每年 30 道题，每题 12 次采样，生成上限 38,912 tokens。逐题核对提示 token、种子、样本编号与评分预算，并验证 24 个分片的 SHA-256 和各检查点的权重哈希一致性。','',
       '| 步数 | Momentum AIME24 | Momentum AIME25 | Momentum 宏平均 | 第一代同期宏平均 | 差值及配对 95% 区间（pp） |',
       '|---:|---:|---:|---:|---:|---:|']
for x in stats:
    a,b=x['correct_by_year']
    m,g,adam=x['macro_percent']
    d,lo,hi=x['paired_pp']['graft']
    lines.append(f"| {x['step']} | {a[0]}/360 | {b[0]}/360 | {m:.2f}% | {g:.2f}% | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
d,lo,hi=stats[-1]['paired_pp']['adam50']
lines+=['',f'AdamW 第 50 步宏平均为 {adam:.2f}%。Momentum 第 50 步相对 AdamW 的差值为 {d:+.2f} pp，配对 95% 区间 [{lo:+.2f}, {hi:+.2f}]。',
        '', '区间按年分别对题目配对重采样，再对两年等权平均。使用 10,000 次重采样及种子 20261211。区间以这次训练得到的模型为条件。','',
        '[逐题结果](aime_per_question.csv) · [配对统计](aime_summary.json) · [原始回执](aime_receipts.json) · [训练指标和固定前缀 loss](METRICS.md)']
(out/'AIME.md').write_text('\n'.join(lines)+'\n')
