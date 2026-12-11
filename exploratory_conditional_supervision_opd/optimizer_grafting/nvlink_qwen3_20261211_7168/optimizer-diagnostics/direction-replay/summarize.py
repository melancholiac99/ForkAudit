"""Audit the seven replay anchors and summarize paired held-out loss improvements."""

import json
from pathlib import Path

import numpy as np


DIR = Path(__file__).resolve().parent
ANCHORS = (('base', 0), *((arm, step) for step in (10, 25, 50) for arm in ('adam', 'graft')))


def aggregate(folds):
    rng = np.random.default_rng(42)
    token_total = 0
    totals = np.zeros(4)
    weights = np.zeros(10000)
    draws = np.zeros((10000, 2))
    for fold in folds:
        rows = fold['rows']
        arms = np.asarray([[row[m] for m in ('adam', 'graft')] for row in rows])
        tokens = np.asarray([row['tokens'] for row in rows])
        moves = np.asarray([fold['adam_move'], fold['graft_move']])
        assert len(rows) == 16 and (tokens > 0).all() and (moves > 0).all()
        assert fold['max_tensor_adaptive_norm_error'] < 2e-6
        efficiency = arms / moves
        totals += np.concatenate((arms.sum(axis=0), efficiency.sum(axis=0)))
        token_total += tokens.sum()
        indices = rng.integers(0, len(rows), (10000, len(rows)))
        differences = np.column_stack((arms[:, 1] - arms[:, 0], efficiency[:, 1] - efficiency[:, 0]))
        draws += differences[indices].sum(axis=1)
        weights += tokens[indices].sum(axis=1)
    a, g, ea, eg = map(float, totals / token_total)
    limits = np.percentile(draws / weights[:, None], [2.5, 97.5], axis=0).T.tolist()
    return dict(adam_gain=a, graft_gain=g, gain_difference=g-a, gain_ci95=limits[0],
                adam_per_move=ea, graft_per_move=eg, per_move_difference=eg-ea, per_move_ci95=limits[1],
                maximum_actual_norm_gap=max(abs(f['graft_move'] / f['adam_move'] - 1) for f in folds))


def results():
    references = {}
    records = []
    for arm, step in ANCHORS:
        path = DIR / f'{arm}-{step}.json'
        item = json.loads(path.read_text())
        assert item['anchor'] == arm and item['checkpoint'] == step
        assert item['hypothetical_update'] == step + 1
        assert item['precision'] == 'FP32 weights, updates and matmuls, FP64 clipped objective'
        assert [fold['source_fold'] for fold in item['folds']] == [0, 1]
        for fold in item['folds']:
            source = set(fold['source_questions'])
            holdout = {(row['question'], row['tokens']) for row in fold['rows']}
            assert len(source) == len(holdout) == 16 and source.isdisjoint(q for q, _ in holdout)
            key = fold['source_fold']
            assert references.setdefault(key, (source, holdout, item['panel_sha256'])) == (
                source, holdout, item['panel_sha256'])
        item['combined'] = aggregate(item['folds'])
        records.append(item)
    assert sum(n for _, held, _ in references.values() for _, n in held) == 44686
    assert references[0][0] == {q for q, _ in references[1][1]}
    assert references[1][0] == {q for q, _ in references[0][1]}
    return records


def format_ci(lo, hi):
    return f'[{lo:+.7f}, {hi:+.7f}]'


def report(records):
    rows = [
        '# Qwen3 7168 单步方向效率',
        '',
        '在同一检查点，以同一折问题的梯度和同一份 AdamW 动量状态构造两个反事实更新。两者使用相同学习率、权重衰减和逐张量自适应步长范数。固定前缀按回答长度交错分为两个互不重叠的 16 题折，一折求梯度，另一折测完整 A loss，再交换。两折共覆盖 32 题和 44,686 个固定续写位置。',
        '',
        '| 参数与动量来源 | 反事实更新 | AdamW 留出 loss 改善 | Grafting 留出 loss 改善 | 改善差（95% 区间） | AdamW 每单位实际移动 | Grafting 每单位实际移动 | 效率差（95% 区间） |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    names = {'adam': 'AdamW', 'graft': 'Grafting', 'base': '共同 Base'}
    for item in records:
        s = item['combined']
        label = names[item['anchor']] + (f" 第 {item['checkpoint']} 步存档" if item['checkpoint'] else '')
        rows.append(
            f"| {label} | {item['hypothetical_update']} | {s['adam_gain']:+.7f} | {s['graft_gain']:+.7f} | "
            f"{s['gain_difference']:+.7f} {format_ci(*s['gain_ci95'])} | "
            f"{s['adam_per_move']:+.7f} | {s['graft_per_move']:+.7f} | "
            f"{s['per_move_difference']:+.7f} {format_ci(*s['per_move_ci95'])} |")
    actual = max(item['combined']['maximum_actual_norm_gap'] for item in records)
    rows.extend([
        '',
        f'改善为更新前 loss 减更新后 loss，正值表示下降。效率使用各折实际 FP32 参数位移，按留出 token 数加权。各折实际全局位移范数的最大相对差为 {actual:.4%}。95% 区间按两折分层，对留出题做配对重采样，条件于这两折梯度和保存的模型状态。',
        '',
        '第 10、25、50 步的记录以保存该步之后的完整状态为起点，分别构造第 11、26、51 次反事实更新。Base 由零动量执行首步。两种训练轨迹上的后期状态均评测。完整 A 目标使用冻结 Base 的 top-16 支持与教师监督。历史首步复验使用训练批 rollout，本回放使用固定续写并在每折留出独立题目。',
        '',
        '[各折与各题结果](results.json) · [回放代码](replay.py) · [FSDP 参数顺序](layout.json) · [运行方式](PROTOCOL.md)',
        '',
    ])
    return '\n'.join(rows)


if __name__ == '__main__':
    data = results()
    for name, content in (('results.json', json.dumps(data, indent=2, allow_nan=False) + '\n'),
                          ('REPORT.md', report(data))):
        out = DIR / name
        tmp = out.with_suffix('.partial')
        tmp.write_text(content)
        tmp.replace(out)
