"""Report the 2048 continuation against the existing matched 7168 run."""
import json
from pathlib import Path

import numpy as np

from metrics import YEARS, compare, panel

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'qwen3-grafting-gen1-nvlink-20261211-135026'
LONG = ROOT.parent / 'qwen3-grafting-gen1-nvlink-7168'
ARMS = ('adam', 'graft')


def load(path):
    return json.loads(path.read_text())


def fixed_loss(rows):
    return sum(row['loss_sum'] for row in rows) / sum(row['tokens'] for row in rows)


def fixed_difference(rows, reference):
    keys = [(r['qid'], r['tokens']) for r in rows]
    assert keys == [(r['qid'], r['tokens']) for r in reference] and len(keys) == 32
    weights = np.array([n for _, n in keys])
    assert weights.sum() == 44686
    diff = np.array([a['loss_sum'] - b['loss_sum'] for a, b in zip(rows, reference, strict=True)])
    draws = np.random.default_rng(42).integers(len(weights), size=(10000, len(weights)))
    interval = np.percentile(diff[draws].sum(axis=1) / weights[draws].sum(axis=1), [2.5, 97.5])
    return {'delta': float(diff.sum()/weights.sum()), 'ci95': interval.tolist()}


def training(root, folder, arm, lo, hi):
    train = root/f'{arm}-{folder}'
    metrics = {}
    for line in (train/'driver.jsonl').read_text().splitlines():
        row = json.loads(line)
        data = row['data']
        if 'actor/grad_norm' in data:
            metrics[row['step']] = data
    assert sorted(metrics) == list(range(lo, hi+1))
    receipts = [json.loads(line) for line in (train/'optimizer.jsonl').read_text().splitlines()]
    assert [row['step'] for row in receipts] == list(range(lo,hi+1))
    assert all(r['arm']==arm and np.isfinite(r['update_norm']) and r['update_norm']>0 for r in receipts)
    return [
        {'step': step, 'response_tokens': data['response_length/mean'],
         'cap_rate': data['response_length/clip_ratio'],
         'loss': -data['critic/advantages/mean_sum_over_k'],
         'step_seconds': data['timing_s/step'], 'update_norm': rec['update_norm']}
        for (step, data), rec in zip(metrics.items(), receipts, strict=True)
    ]


def result():
    base, _, gold = panel(LONG/'answer-budget/base-eval', 'base')
    panels = {'2048_step10': OLD/'eval-step10', '2048_step25': ROOT/'eval-step25',
              '7168_step10': LONG/'eval-step10', '7168_step25': LONG/'eval-step25'}
    contrast, counts = {}, {}
    for label, folder in panels.items():
        contrast[label], counts[label] = {}, {}
        official = load(folder/'aime-results.json')
        for arm in ARMS:
            row, n, keys = panel(folder, arm)
            assert keys == gold
            assert row['correct'] == sum(official[str(y)][arm]['correct'] for y in YEARS)
            assert row['normal_stop'] + row['length_capped'] == row['total'] == 720
            contrast[label][arm], counts[label][arm] = row, n
        contrast[label]['graft_minus_adam'] = compare(counts[label]['graft'], counts[label]['adam'])
    temporal, budget = {}, {}
    for arm in ARMS:
        temporal[arm] = compare(counts['2048_step25'][arm], counts['2048_step10'][arm])
        budget[arm] = compare(counts['2048_step25'][arm], counts['7168_step25'][arm])
    differences = {
        k: {y: counts[k]['graft'][y] - counts[k]['adam'][y] for y in YEARS}
        for k in panels
    }
    budget['interaction'] = compare(differences['2048_step25'], differences['7168_step25'])
    temporal['interaction'] = compare(differences['2048_step25'], differences['2048_step10'])

    fp_short = load(ROOT/'fixed-metrics.json')
    fp_long = load(LONG/'optimizer-diagnostics/fixed-metrics.json')
    assert (ROOT/'eval-step10/panel.json').read_bytes() == (LONG/'eval-step10/panel.json').read_bytes()
    fixed = {'base': fixed_loss(fp_short['base'])}
    for cap, source in (('2048',fp_short), ('7168',fp_long)):
        fixed[cap] = {arm:fixed_loss(source[f'{arm}_25']) for arm in ARMS}
        fixed[cap]['graft_minus_adam'] = fixed_difference(source['graft_25'], source['adam_25'])
    fixed['2048_minus_7168'] = {a:fixed_difference(fp_short[f'{a}_25'],fp_long[f'{a}_25']) for a in ARMS}
    train = {a: training(OLD,10,a,1,10)+training(ROOT,25,a,11,25) for a in ARMS}
    long_train = {a: training(LONG,10,a,1,10)+training(LONG,50,a,11,50)[:15] for a in ARMS}
    resources = {}
    for cap, runs in (('2048',train), ('7168',long_train)):
        resources[cap] = {
            arm: {'gpu_hours': 4*sum(r['step_seconds'] for r in rows)/3600,
                  'response_tokens': sum(round(64*r['response_tokens']) for r in rows)}
            for arm, rows in runs.items()
        }
    replay = load(ROOT/'eval-step25/answer-budget.json')
    for label in ('2048_step25','7168_step25'):
        for arm in ARMS:
            row = replay['arms'][f'{label}_{arm}']
            assert row['checks']['stored_correct'] == contrast[label][arm]['correct']
    return {'base':base,'aime':contrast,'2048_gain_10_to_25':temporal,'2048_minus_7168_at_25':budget,
            'fixed_loss':fixed,'online_2048':train,'resources_through_25':resources,'replay':replay}


def interval(record, scale=100, decimals=2):
    a,b=record['ci95']
    return f"{scale*record['delta']:+.{decimals}f} [{scale*a:+.{decimals}f}, {scale*b:+.{decimals}f}]"


def pct(n, total):
    return f'{n/total:.2%}'


def report(r):
    lines = [
        '# Qwen3 2048 token 续训至第 25 步',
        '',
        '两组直接从各自的 2048 第 10 步四卡检查点恢复模型、优化器和 dataloader，从第 11 步续训至第 25 步。保留 seed 42、完整 A、2048 回答上限和每步 64 道题。续训进程重新初始化 rollout 的采样流。',
        '',
        '## 长预算 AIME',
        '',
        '| 训练上限 / 步数 | 优化器 | 正确数 | 准确率 | 平均推理 token | 缺答率 | 触顶率 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    names = {'adam': 'AdamW', 'graft': 'Grafting', 'Base': 'Base'}
    rows = [('Base', 'Base', r['base'])]
    rows.extend((label.replace('_step', ' / '), arm, entry[arm])
                for label, entry in r['aime'].items() for arm in ARMS)
    for label, arm, row in rows:
        n=row['total']
        lines.append(f"| {label} | {names[arm]} | {row['correct']} / {n} | "
                     f"{pct(row['correct'],n)} | {row['average_tokens']:,.0f} | "
                     f"{pct(row['missing_boxed_answer'],n)} | {pct(row['length_capped'],n)} |")
    lines.extend(['','| 对照 | AdamW（百分点） | Grafting（百分点） | Grafting 优势变化（百分点） |',
                  '| --- | ---: | ---: | ---: |'])
    for name,key in (('2048 第 25 步 − 第 10 步','2048_gain_10_to_25'),
                     ('第 25 步 2048 − 7168','2048_minus_7168_at_25')):
        row=r[key]
        lines.append(f"| {name} | {interval(row['adam'])} | {interval(row['graft'])} | {interval(row['interaction'])} |")
    lines.extend(['','| 训练上限 / 步数 | Grafting − AdamW（百分点） |',
                  '| --- | ---: |'])
    for label,row in r['aime'].items():
        lines.append(f"| {label.replace('_step',' / ')} | {interval(row['graft_minus_adam'])} |")
    lines.extend(['','AIME 2024/2025 各 30 题，每题 12 条，Non-thinking、temperature 0.7、top-p 0.95，评测上限 38,912 token。括号内为按年分层、按题配对的 95% 区间，条件于本次训练种子。',
                  '', '## 固定前缀完整 A loss', '',
                  '| 第 25 步训练上限 | AdamW | Grafting | Grafting − AdamW（95% 区间） |',
                  '| --- | ---: | ---: | ---: |'])
    for cap in ('2048','7168'):
        f=r['fixed_loss'][cap]
        lines.append(f"| {cap} | {f['adam']:.6f} | {f['graft']:.6f} | {interval(f['graft_minus_adam'],1,6)} |")
    change = r['fixed_loss']['2048_minus_7168']
    lines.extend(['',f"第 25 步以 2048 减 7168，AdamW 的固定 loss 差为 {interval(change['adam'],1,6)}，"
                  f"Grafting 为 {interval(change['graft'],1,6)}。两组的变化方向不同。",
                  '',f"Base 固定 loss 为 {r['fixed_loss']['base']:.6f}。固定前缀为同一组 32 道题、44,686 个续写位置。",
                  '', '| 第 25 步训练上限 | AdamW GPU-hours | Grafting GPU-hours | AdamW 回答 token | Grafting 回答 token |',
                  '| --- | ---: | ---: | ---: | ---: |'])
    for cap, table in r['resources_through_25'].items():
        a,g=(table[arm] for arm in ARMS)
        lines.append(f"| {cap} | {a['gpu_hours']:.2f} | {g['gpu_hours']:.2f} | "
                     f"{a['response_tokens']:,} | {g['response_tokens']:,} |")
    lines.extend(['', '上述 GPU-hours 使用四卡训练步计时，初始化、checkpoint 写盘和独立 AIME 评测时间另计。',
                  '', '| 2048 训练步 | 优化器 | 在线完整 A loss | 平均回答 token | 训练触顶率 |',
                  '| --- | --- | ---: | ---: | ---: |'])
    for arm in ARMS:
        for step in (10,25):
            row=r['online_2048'][arm][step-1]
            assert row['step']==step
            lines.append(f"| {step} | {names[arm]} | {row['loss']:.6f} | {row['response_tokens']:.0f} | {row['cap_rate']:.2%} |")
    lines.extend(['','## 第 25 步首次正确出框','',
                  '| 推理预算 | AdamW 2048 | Grafting 2048 | AdamW 7168 | Grafting 7168 |',
                  '| ---: | ---: | ---: | ---: | ---: |'])
    replay=r['replay']
    for i,b in enumerate(replay['budgets']):
        if b in (4096,8192,16384,38912):
            groups=(f'{x}_{a}' for x in ('2048_step25','7168_step25') for a in ARMS)
            values=[pct(replay['arms'][x]['counts']['ever_correct_box'][i],720) for x in groups]
            lines.append('| '+' | '.join([f'{b:,}',*values])+' |')
    lines.extend(['','回放截取已经生成的长回答前缀。汇总同时保留首次正确出框、最后闭合框和实际结束时准确率。','',
                  '续训入口先核对两份已解析配置和其各自的第 10 步来源。评测以逐题索引加 1001 为生成 seed。固定前缀使用保存的 FP32 权重，AIME 使用同一检查点派生的 BF16 权重。','',
                  '[逐题指标与诊断](results.json) · [固定前缀逐题分数](fixed-metrics.json) · [续训入口](train-through-25.sh) · [评测入口](evaluate-through-25.sh) · [启动器改动](launcher-25.patch)',''])
    return '\n'.join(lines)


if __name__ == '__main__':
    out=result()
    for name, content in (('results.json',json.dumps(out,indent=2,allow_nan=False)+'\n'), ('REPORT.md',report(out))):
        target=ROOT/name
        temporary=target.with_suffix('.writing')
        temporary.write_text(content)
        temporary.replace(target)
