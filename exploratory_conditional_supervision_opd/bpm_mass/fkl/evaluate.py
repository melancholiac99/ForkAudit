"""Continue capped answers, regrade both budgets and write matched question-level results."""
import argparse
import gzip
import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parent))
from common import ROOT, STUDENT, data, design, hash_ids, eval_msg, save, template
from long_budget import generate

HISTORICAL = Path('/mnt/data4/ForkAudit/bpm-mass')
ARMS = ('Base','BPM','Mass')
BUDGETS = ('2048','8192')
OUT = ROOT/'long-budget'


def original(arm):
    return ROOT/'engine/Base-eval.out.json' if arm == 'Base' else ROOT/arm/'evaluation.json'


def tail_repeat(ids):
    tail = ids[-512:]
    return len(tail) == 512 and len({tuple(tail[i:i+8]) for i in range(505)}) / 505 < .5


def grade(arm):
    from grade import graders
    from transformers import AutoTokenizer
    assert importlib.metadata.version('math-verify') == '0.8.0'
    tok = AutoTokenizer.from_pretrained(STUDENT, local_files_only=True)
    extract, correct = graders()
    _, gold = data()
    source = original(arm)
    raw = design.read(source)
    source_hash = design.sha(source)
    assert len(raw['rows']) == len(gold) == 468
    assert raw['prompt_hash'] == hash_ids([template(tok, eval_msg(q)) for q in gold])
    old_base = design.read(HISTORICAL/'long-budget/Base.graded.json') if arm == 'Base' else None
    if old_base:
        assert old_base['source_sha256'] == source_hash
    stops = set(design.read(STUDENT/'generation_config.json')['eos_token_id'])
    rows = []
    for i, (ref, rec) in enumerate(zip(gold, raw['rows'], strict=True)):
        assert ref['unique_id'] == rec['id'] and len(rec['ids']) == rec['length']
        ids = rec['ids']
        reason = generate.finish_reason(rec['reason'], ids, stops)
        row = {'id': rec['id']}
        for budget in BUDGETS:
            if budget == '8192' and reason == 'length':
                assert len(ids) == 2048
                dest = HISTORICAL/'long-budget' if arm == 'Base' else OUT
                ext = design.read(dest/arm/f'{i:03d}.json')
                assert ext['id'] == rec['id'] and ext['cap'] == 8192 and ext['source_sha256'] == source_hash
                if arm != 'Base':
                    assert raw['key'] == f"{arm}-eval-{ext['policy'][:16]}"
                else:
                    assert ext['policy'] == 'Base'
                assert 0 < len(ext['suffix']) <= 6144
                ids = ids + ext['suffix']
                reason = generate.finish_reason(ext['reason'], ext['suffix'], stops)
            assert reason in ('length','stop') and (reason != 'length' or len(ids) == int(budget))
            ans = extract(tok.decode(ids, skip_special_tokens=True))
            values = dict(answer=ans, correct=bool(correct(ans,ref['answer'])), missing=not bool(ans),
                          length=len(ids), reason=reason, tail_repeat=tail_repeat(ids))
            if old_base:
                old = old_base['rows'][i]
                assert old['id'] == rec['id']
                for key, val in old['short' if budget == '2048' else 'long'].items():
                    assert values[key] == val, (rec['id'], key)
            row[budget] = values
        rows.append(row)
    save(OUT/f'{arm}.graded.json', dict(source_sha256=source_hash, rows=rows))
    print('verified', arm, len(rows), flush=True)


def report():
    graded = {a:design.read(OUT/f'{a}.graded.json') for a in ARMS}
    ids = [r['id'] for r in graded['Base']['rows']]
    assert len(set(ids)) == len(ids) == 468
    for obj in graded.values():
        assert [r['id'] for r in obj['rows']] == ids
    indices = np.random.default_rng(42).integers(0,468,(10000,468))
    summary = {}
    contrasts = {}
    scores = {}
    for arm, obj in graded.items():
        summary[arm] = {}
        scores[arm] = {}
        for budget in BUDGETS:
            v = [r[budget] for r in obj['rows']]
            scores[arm][budget] = np.array([int(r['correct']) for r in v])
            summary[arm][budget] = dict(correct=int(scores[arm][budget].sum()),
                missing=sum(r['missing'] for r in v), mean_length=float(np.mean([r['length'] for r in v])),
                capped=sum(r['reason']=='length' for r in v), tail_repeat=sum(r['tail_repeat'] for r in v))
    for a,b in (('BPM','Base'),('Mass','Base'),('Mass','BPM')):
        pair = contrasts[a+'-'+b] = {}
        for budget in BUDGETS:
            d = scores[a][budget] - scores[b][budget]
            pair[budget] = dict(difference=float(d.mean()), ci=np.quantile(d[indices].mean(1),[.025,.975]).tolist(),
                                wins=int((d>0).sum()), losses=int((d<0).sum()))
    with (FOLDER/'questions.jsonl.gz').open('wb') as f, gzip.GzipFile(fileobj=f,mode='wb',mtime=0) as gz:
        for i, qid in enumerate(ids):
            gz.write((json.dumps(dict(id=qid, results={a:graded[a]['rows'][i] for a in ARMS}))+'\n').encode())
    runs = {}
    for a in ('BPM','Mass'):
        steps = [design.read(ROOT/a/f'step-{i:02d}.json') for i in range(1,51)]
        assert all(s['arm']==a and s['beta']==0 and s['step']==i for i,s in enumerate(steps,1))
        runs[a] = dict(steps=steps, first_check=design.read(ROOT/a/'first-check.json'),
                       archive_sha256=design.read(ROOT/a/'weights.json')['sha256'])
    gain = contrasts['BPM-Base']['2048']['ci'][0] > 0
    noninferior = gain and contrasts['Mass-BPM']['2048']['ci'][0] > -.02
    save(FOLDER/'results.json',dict(summary=summary, contrasts=contrasts,runs=runs, n=len(ids), seed=42,
         source_sha256={a:graded[a]['source_sha256'] for a in ARMS}, bpm_gain=gain, mass_noninferior=noninferior,
         questions_sha256=design.sha(FOLDER/'questions.jsonl.gz'),grader_sha256=design.sha(
         Path('/mnt/data/ForkAudit/math-opsd/source/eval/evaluate_math.py'))))
    lines = ['# BPM-FKL 与 Mass-FKL 的双卡跨词表对照','',
             'Qwen3-8B → Phi-3.5-mini-instruct。两组使用相同首批，以种子 42 各完成 50 次全参数 AdamW 更新。按各自当前策略采样，每步 64 题，内容使用前向 KL，截断处使用教师软停止监督。','',
             '| 组别 | 预算 | 正确 / 468 | 准确率 | 平均长度 | 触顶 | 缺答 | 末尾重复 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for a in ARMS:
        for budget, v in summary[a].items():
            lines.append(f"| {a} | {budget} | {v['correct']} | {v['correct']/468:.2%} | {v['mean_length']:.1f} | {v['capped']} | {v['missing']} | {v['tail_repeat']} |")
    lines += ['', '| 配对差值，百分点 | 2048，95% 区间 | 8192，95% 区间 |','|---|---:|---:|']
    for pair, obj in contrasts.items():
        cells = [f"{v['difference']*100:+.2f} [{v['ci'][0]*100:+.2f}, {v['ci'][1]*100:+.2f}]" for v in obj.values()]
        lines.append('| '+' | '.join([pair,*cells])+' |')
    lines += ['', '在主评测预算 2048 下，BPM 相对 Base 的正收益判据'+('成立。' if gain else '未满足。')+
              'Mass 相对 BPM 的条件非劣效判据'+('成立。' if noninferior else '未满足。'),
              '', '8192 仅从原触顶前缀继续贪心解码。Base 在两个预算的 468 项判分均逐题复核。末尾重复率的分母为全体 468 题，表中给出计数。配对区间衡量题目抽样不确定性。跨轮比较同时涉及散度和截断监督变更，无法单独估计各项改动的因果贡献。',
              '', '[方案](DECISIONS.md) · [逐题数据](questions.jsonl.gz) · [聚合与训练记录](results.json)']
    excluded = {a:sum(s['skipped'] for s in runs[a]['steps']) for a in runs}
    lines.insert(-2, f"训练中每组生成 3,200 条回答。按共同字节对齐条件，BPM 跳过 {excluded['BPM']} 条，Mass 跳过 {excluded['Mass']} 条。第 19 批曾因 EOS 与长度上限重合中断，第 37 批曾因教师 Unicode 规范化改变字节中断，两次均从完整 AdamW 恢复点继续。")
    (FOLDER/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['generate','grade','report'])
    parser.add_argument('arm', choices=ARMS, nargs='?')
    args = parser.parse_args()
    if args.action == 'generate':
        assert args.arm in ('BPM','Mass')
        stops = set(design.read(STUDENT/'generation_config.json')['eos_token_id'])
        n = sum(generate.finish_reason(r['reason'], r['ids'], stops)=='length'
                for r in design.read(original(args.arm))['rows'])
        if n:
            generate.main({args.arm:n})
    elif args.action == 'grade':
        grade(args.arm)
    else:
        report()
