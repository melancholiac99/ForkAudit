import argparse
import csv
import hashlib
import json
from pathlib import Path


def load_json(path):
    return json.loads(path.read_text())


def rate(count, total):
    return f'{100 * count / total:.2f}%'


def delta(entry):
    low, high = entry['ci95']
    point = round(entry['delta'] * 100, 2) + 0.0
    return f"{point:+.2f} [{low * 100:+.2f}, {high * 100:+.2f}]"


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_aime(run, curve, replay):
    trace_groups = ('base', 'adam_2048', 'graft_2048', 'adam_7168', 'graft_7168')
    expected = {
        'base': curve['base']['correct'],
        **{f'{arm}_2048': curve['2048_step10'][arm]['correct'] for arm in ('adam', 'graft')},
        **{f'{arm}_7168': curve['7168_step10'][arm]['correct'] for arm in ('adam', 'graft')},
    }
    assert replay['budgets'][-1] == 38912 and replay['samples_per_question'] == 12
    for label in trace_groups:
        local = replay['arms'][label]
        assert local['checks']['stored_correct'] == expected[label]
        assert local['checks']['full_last_box_grade_differs_from_stored'] == 0
        assert local['counts']['ended_correct'][-1] == expected[label]
    old_run = run.parent / 'qwen3-grafting-gen1-nvlink-20261211-135026'
    for run_dir, step, label in (
        (old_run, 10, '2048_step10'),
        *((run, st, f'7168_step{st}') for st in (10, 25, 50)),
    ):
        summary = load_json(run_dir / f'eval-step{step}' / 'aime-results.json')
        for arm in ('adam', 'graft'):
            assert curve[label][arm]['correct'] == sum(summary[y][arm]['correct'] for y in ('2024', '2025'))
            assert curve[label][arm]['total'] == 720
            assert sum(curve[label][arm]['finish_reasons'].values()) == 720
    assert curve['base']['total'] == 720
    assert sum(curve['base']['finish_reasons'].values()) == 720


def write_report(run, output, curve, replay, comparison, diagnostics, checkpoint_replay=None):
    traces = load_json(output / 'trace-review-7168' / 'per-answer-summary.json')
    lines = [
        '# Qwen3 7168 token 对照 · 10、25、50 步能力曲线',
        '',
        '两组从同一份 Qwen3-1.7B Base 出发，各训练 50 步。每个检查点用 Non-thinking 模板跑 AIME 2024/2025 各 30 题，每题独立采样 12 次，temperature 0.7，top-p 0.95，生成上限 38,912 token。同一份 Base 评测供两种训练长度共用。',
        '',
        '## 长预算 AIME',
        '',
        '| 训练预算 / 步数 | 模型 | 正确数 / 720 | 准确率 | 平均推理 token | 缺答率 | 正常停止率 | 触及生成上限 | 相对 Base（百分点，95% 区间） |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    names = {'adam': 'AdamW', 'graft': 'Grafting', 'base': 'Base'}
    labels = {'2048_step10': '2048 / 10', **{f'7168_step{step}': f'7168 / {step}' for step in (10, 25, 50)}}
    entries = [('—', 'base', curve['base'])]
    for key, label in labels.items():
        entries.extend((label, arm, curve[key][arm]) for arm in ('adam', 'graft'))
    for label, arm, row in entries:
        total = row['total']
        against_base = delta(row['minus_base']) if arm != 'base' else '—'
        lines.append(f"| {label} | {names[arm]} | {row['correct']} / {total} | {rate(row['correct'], total)} | "
                     f"{row['average_tokens']:,.0f} | {rate(row['missing_boxed_answer'], total)} | "
                     f"{rate(row['normal_stop'], total)} | {rate(row['length_capped'], total)} | {against_base} |")
    lines.extend([
        '',
        '| 训练预算 / 步数 | Grafting − AdamW（百分点，95% 区间） |',
        '| --- | ---: |',
    ])
    for label, display in labels.items():
        lines.append(f"| {display} | {delta(curve[label]['graft_minus_adam'])} |")
    lines.extend([
        '',
        '| 7168 训练区间 | AdamW 准确率变化 | Grafting 准确率变化 | Grafting 增量 − AdamW 增量 |',
        '| --- | ---: | ---: | ---: |',
    ])
    for label, change in curve['within_arm_changes'].items():
        start, end = label.split('_to_')
        lines.append(f"| {start} → {end} | {delta(change['adam'])} | {delta(change['graft'])} | "
                     f"{delta(change['grafting_gain_minus_adamw_gain'])} |")
    adam25, graft25 = (curve['7168_step25'][arm] for arm in ('adam', 'graft'))
    gap25 = 100 * curve['7168_step25']['graft_minus_adam']['delta']
    late_gap = curve['7168_step50']['graft_minus_adam']
    late_lo, late_hi = late_gap['ci95']
    if late_lo > 0:
        late_conclusion = '第 50 步仍观察到 Grafting 的准确率优势，配对区间全为正。'
    elif late_hi < 0:
        late_conclusion = '第 50 步准确率排名反转，配对区间全为负。'
    else:
        late_conclusion = '第 50 步组间准确率差距的配对区间跨过 0，当前样本无法区分两组。'
    budget_changes = curve['step10_budget_changes']
    lines.extend([
        '',
        '变化和差值均以百分点报告，方括号为按年分层、按题配对的 95% 区间。',
        '',
        f"7168 的第 10 步 Grafting 已显示明显的早期准确率优势。第 25 步 AdamW 提升到 {rate(adam25['correct'], 720)}，接近 Grafting 的 {rate(graft25['correct'], 720)}，组间差距缩至 {gap25:.2f} 个百分点。{late_conclusion}",
        '',
        f"第 10 步从 2048 增至 7168 后，AdamW 变化 {delta(budget_changes['adam'])} 个百分点，Grafting 变化 {delta(budget_changes['graft'])}，两组差值变化 {delta(curve['step10_budget_interaction'])}。两个训练预算各只有一个训练种子，区间反映按题配对、按年分层重采样。",
        '',
        '## 训练时的回答长度和触顶',
        '',
        '| 回答上限 / 步数 | AdamW 平均 token | Grafting 平均 token | AdamW 触顶率 | Grafting 触顶率 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for budget in ('2048', '7168'):
        for step in (4, 10):
            a, g = (comparison[budget][arm][step - 1] for arm in ('adam', 'graft'))
            assert a['step'] == g['step'] == step
            lines.append(f"| {budget} / {step} | {a['response_tokens']:,.0f} | {g['response_tokens']:,.0f} | "
                         f"{a['clip_rate']:.2%} | {g['clip_rate']:.2%} |")
    with (run / 'optimizer-diagnostics' / 'online.csv').open(newline='') as stream:
        online = {(row['arm'], int(row['step'])): row for row in csv.DictReader(stream)}
    for step in (25, 50):
        a, g = (online[arm, step] for arm in ('adam', 'graft'))
        lines.append(f"| 7168 / {step} | {float(a['response_tokens_mean']):,.0f} | {float(g['response_tokens_mean']):,.0f} |"
                     f" {float(a['rollout_cap_rate']):.2%} | {float(g['rollout_cap_rate']):.2%} |")
    lines.extend([
        '',
        '每行使用对应训练步的 64 条 rollout。7168 降低了 Grafting 的训练触顶率，前 10 步依然有大量回答跑满新上限。固定前缀优势保持，AIME 优势较原先 2048 的第 10 步缩小。',
        '',
        '## 达到相近准确率所用的训练资源',
        '',
        '| 步数 | AdamW 累计 GPU-hours | Grafting 累计 GPU-hours | AdamW 累计回答 token | Grafting 累计回答 token |',
        '| ---: | ---: | ---: | ---: | ---: |',
    ])
    for step, item in diagnostics['checkpoints'].items():
        ar, gr = (item[arm]['resources'] for arm in ('adam', 'graft'))
        lines.append(f"| {step} | {ar['allocated_gpu_hours_to_save']:.2f} | {gr['allocated_gpu_hours_to_save']:.2f} | "
                     f"{ar['response_tokens_cumulative']:,} | {gr['response_tokens_cumulative']:,} |")
    a25 = diagnostics['checkpoints']['25']['adam']['resources']
    g10 = diagnostics['checkpoints']['10']['graft']['resources']
    cost_reduction = 1 - g10['allocated_gpu_hours_to_save'] / a25['allocated_gpu_hours_to_save']
    tokens_reduction = 1 - g10['response_tokens_cumulative'] / a25['response_tokens_cumulative']
    lines.extend([
        '',
        f"在已测检查点中，Grafting 第 10 步与 AdamW 第 25 步都约为 31% 正确率。前者累计占卡少 {cost_reduction:.0%}、累计回答 token 少 {tokens_reduction:.0%}。GPU-hours 包含训练初始化与保存，独立 AIME 评测时间另计。检查点间的达标时间未测量。",
        '',
        '## 同一固定前缀',
        '',
        '| 训练预算 / 步数 | AdamW 完整 A loss | Grafting 完整 A loss | Grafting − AdamW（按题配对 95% 区间） |',
        '| --- | ---: | ---: | ---: |',
    ])
    old = comparison['2048']['fixed-prefix']['summary']['loss_sum']
    old_lo, old_hi = old['ci95']
    lines.append(f"| 2048 / 10 | {old['mean']['adam']:.6f} | {old['mean']['graft']:.6f} | "
                 f"{old['graft_minus_adam']:+.6f} [{old_lo:+.6f}, {old_hi:+.6f}] |")
    for step, item in diagnostics['checkpoints'].items():
        d = item['grafting_minus_adam_fixed_loss']
        lo, hi = d['ci95']
        lines.append(f"| 7168 / {step} | {item['adam']['fixed_loss']['mean']:.6f} | {item['graft']['fixed_loss']['mean']:.6f} | "
                     f"{d['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}] |")
    base = diagnostics['base']['fixed_loss']['mean']
    path_at_50 = diagnostics['checkpoints']['50']
    a, g = (path_at_50[arm] for arm in ('adam', 'graft'))
    efficiency_ratio = g['cumulative_efficiency']['mean'] / a['cumulative_efficiency']['mean']
    gain = comparison['fixed_loss_gain_interaction']
    lo, hi = gain['ci95']
    lines.extend([
        '',
        f"Base 固定 loss 为 {base:.6f}。至第 50 步，AdamW 累计移动 {a['update_path']:.6f}，Grafting 累计移动 {g['update_path']:.6f}，Grafting 每单位路径的累计固定 loss 改善为 AdamW 的 {efficiency_ratio:.2f} 倍。这里的路径是每步实际更新 L2 范数之和。",
        '',
        f"第 10 步扩大训练长度后，Grafting 的固定前缀 loss 优势变化为 {gain['mean']:+.6f}，95% 区间 [{lo:+.6f}, {hi:+.6f}]。固定前缀共 32 道题、44,686 个续写 token。",
        '第 5 步保留了在线训练数据。固定前缀复算使用实际保存的 Base 和第 10、25、50 步权重。',
        '依据顺序采样配置、训练集过滤总数与检查点保存的已消费样本数，核对了训练最多可能读到的前 3,209 道题。固定前缀的 32 道题与这些样本的题号和标准化题面均无交集。',
        '',
    ])
    direction_path = run / 'optimizer-diagnostics' / 'direction-replay' / 'results.json'
    if direction_path.is_file():
        direction = load_json(direction_path)
        expected_anchors = {('base', 0), *((arm, step) for step in (10, 25, 50) for arm in ('adam', 'graft'))}
        assert len(direction) == len(expected_anchors)
        assert {(row['anchor'], row['checkpoint']) for row in direction} == expected_anchors
        assert {row['panel_sha256'] for row in direction} == {sha(run / 'eval-step10' / 'panel.json')}
        first = next(row['combined'] for row in direction if row['anchor'] == 'base')
        low, high = first['gain_ci95']
        lines.extend([
            '## 单步更新方向',
            '',
            f"从共同 Base 出发，等自适应更新范数的首步回放中，AdamW 的留出 loss 改善为 {first['adam_gain']:.6f}，Grafting 为 {first['graft_gain']:.6f}，差为 {first['gain_difference']:+.6f}，95% 配对区间 [{low:+.6f}, {high:+.6f}]。两次实际参数位移的最大相对差为 {first['maximum_actual_norm_gap']:.4%}。",
            '',
            '第 10、25、50 步分别对两条训练路径的存档做了相同回放。局部增益随检查点和动量状态变化。',
            '',
            '[七个起点的完整单步方向回放](../optimizer-diagnostics/direction-replay/REPORT.md)',
            '',
        ])
    lines.extend([
        '## 正确答案首次出框',
        '',
        '| 推理预算 | Base | AdamW 2048 | Grafting 2048 | AdamW 7168 | Grafting 7168 |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    arms = ('base', 'adam_2048', 'graft_2048', 'adam_7168', 'graft_7168')
    for i, budget in enumerate(replay['budgets']):
        vals = [rate(replay['arms'][key]['counts']['ever_correct_box'][i], 720) for key in arms]
        lines.append('| ' + ' | '.join([f'{budget:,}', *vals]) + ' |')
    lines.extend([
        '',
        '此处沿用现有长生成的前缀，按至少出现一个正确闭合答案框计数。首次出框可能晚于模型在正文中算出答案，短预算数字也包含尚未完成作答的样本。完整输出同时记录最后一个闭合框和已结束且答对。',
        '',
        '| Grafting 训练预算 | 8192 token 内正确出框 | 8192 token 内无正确框已结束 | 8192 token 后首次答对 / 当时仍生成且未答对 |',
        '| ---: | ---: | ---: | ---: |',
    ])
    for budget in ('2048', '7168'):
        row = traces[budget]['budgets']['8192']
        lines.append(f"| {budget} | {row['already_correct_box']} / 720 | {row['ended_without_correct_box']} / 720 | "
                     f"{row['later_first_correct_box']} / {row['still_generating_no_correct_box']} |")
    lines.extend([
        '',
        '两种训练长度的第 10 步 Grafting 都超过共同 Base；两组 AdamW 也都高于 Base。7168 Grafting 更常在 8192 token 内正确出框，也更常早早以错误答案结束，继续生成的样本后段较少首次得到正确答案。这三项共同解释了已有回答里最终准确率的差异。固定前缀 loss 提供了更早贴合教师监督的证据，轨迹则显示模型使用推理预算的方式也变了。两种机制各占多少仍需干预实验辨别。',
        '',
    ])
    if checkpoint_replay is not None:
        lines.extend([
            '### 7168 训练各检查点的首次正确出框',
            '',
            '| 推理预算 | AdamW 10 | Grafting 10 | AdamW 25 | Grafting 25 | AdamW 50 | Grafting 50 |',
            '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        labels = [f'{arm}{step}' for step in (10, 25, 50) for arm in ('adam', 'graft')]
        for i, budget in enumerate(checkpoint_replay['budgets']):
            if budget in (2048, 4096, 8192, 16384, 38912):
                values = [rate(checkpoint_replay['arms'][label]['counts']['ever_correct_box'][i], 720)
                          for label in labels]
                lines.append('| ' + ' | '.join([f'{budget:,}', *values]) + ' |')
        lines.extend([
            '',
            'Grafting 第 25 步在更短的回答前缀里首次出框较少，完整生成的正确数仍高于第 10 步，增量集中在后段。第 25、50 步的首次正确出框曲线接近。区间和逐题计数见回放结果。',
            '',
            '[各检查点逐题回放与配对区间](checkpoint-answer-budget.json)',
            '',
        ])
    lines.extend([
        '## 复现记录',
        '',
        '缺答指评分器未能从最后一个答案框抽取到非空答案。正常停止和触及上限按生成引擎的逐条结束原因计数。每个 720 条面板经过题目、样本 ID、逐题种子、生成 token 长度和金标准一致性核对。GitHub 归档包含逐题汇总和脚本，原始生成与模型检查点保存在实验服务器。',
        '',
        '[逐题 AIME 与能力曲线](aime-learning-curve.json) · [训练预算比较与固定前缀](comparison.json) · [回放逐题结果](answer-budget.json) · [逐步训练指标与效率](../optimizer-diagnostics/REPORT.md)',
        '',
        '[7168 第 10 步轨迹统计](trace-review-7168/trace-summary.json) · [两个 Grafting 预算的逐条汇总](trace-review-7168/per-answer-summary.json) · [Thinking 标签检查](trace-review-7168/mode-markers.json) · [检查点和恢复记录](checkpoints-and-recovery.json) · [能力曲线图](aime-learning-curve.png)',
        '',
        '[运行与恢复说明](reproduce/README.md)',
        '',
        '### 输入校验',
        '',
    ])
    input_paths = {
        'AIME 2024': Path('/root/data/forkaudit/src/Rethinking-OPD/datasets/test_data/AIME24/test.parquet'),
        'AIME 2025': run/'eval-step10'/'aime25.parquet',
        '固定前缀 panel': run/'eval-step10'/'panel.json',
    }
    for name, source in input_paths.items():
        lines.append(f"- {name} SHA-256 为 `{sha(source)}`。")
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    root = args.run.resolve()
    output = root / 'final-report'
    paths = {
        'aime-learning-curve.json': root/'aime-learning-curve.json',
        'comparison.json': root/'comparison.json',
        'answer-budget.json': root/'answer-budget'/'all-results.json',
    }
    curve, comparison, replay = (load_json(path) for path in paths.values())
    diagnostics = load_json(root/'optimizer-diagnostics'/'efficiency.json')
    verify_aime(root, curve, replay)
    checkpoint_path = root/'answer-budget'/'checkpoint-answer-budget.json'
    checkpoints = load_json(checkpoint_path) if checkpoint_path.is_file() else None
    if checkpoints is not None:
        assert checkpoints['samples_per_question'] == 12 and checkpoints['budgets'][-1] == 38912
        for step in (10, 25, 50):
            for arm in ('adam', 'graft'):
                row = checkpoints['arms'][f'{arm}{step}']
                expected = curve[f'7168_step{step}'][arm]['correct']
                assert row['checks']['stored_correct'] == row['counts']['ended_correct'][-1] == expected
        paths['checkpoint-answer-budget.json'] = checkpoint_path
    write_report(root, output, curve, replay, comparison, diagnostics, checkpoints)
    for name, path in paths.items():
        (output/name).write_bytes(path.read_bytes())
    print(output/'REPORT.md')


if __name__ == '__main__':
    main()
