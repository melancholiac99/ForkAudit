"""Report the matched Qwen3 2048-token Grafting continuation to step 50."""

import json
from pathlib import Path
import subprocess
import sys

from metrics import compare, panel

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
EVAL = ROOT / 'eval-step50'
STEP25 = RUNS / 'qwen3-grafting-gen1-nvlink-2048-step25'
MOMENTUM = RUNS / 'qwen3-grafting-gen1-nvlink-2048-momentum'
LONG = RUNS / 'qwen3-grafting-gen1-nvlink-7168'
BASE = '/root/data/forkaudit/assets/models/Qwen3-1.7B-boot'


def read(path):
    return json.loads(path.read_text())


def write(path, contents):
    temporary = path.with_suffix('.writing')
    temporary.write_text(contents)
    temporary.replace(path)


def main():
    new, counts, keys = panel(EVAL, 'graft')
    assert json.loads(json.dumps(new)) == read(EVAL / 'aime-results.json') and new['total'] == 720
    references = [
        ('2048 Grafting @25', STEP25 / 'eval-step25', 'graft'),
        ('7168 Grafting @50', LONG / 'eval-step50', 'graft'),
        ('2048 Momentum @50', MOMENTUM / 'eval-step50', 'momentum'),
    ]
    comparisons = {}
    for name, path, arm in references:
        values, ref, official_keys = panel(path, arm)
        assert keys == official_keys
        comparisons[name] = {'aime': values, 'paired': compare(counts, ref)}
    training = ROOT / 'graft-50'
    with (training / 'optimizer.jsonl').open() as handle:
        optimizer = [json.loads(line) for line in handle]
    with (training / 'driver.jsonl').open() as handle:
        log = [json.loads(line) for line in handle]
    events = [row for row in log if 'actor/grad_norm' in row['data']]
    assert [row['step'] for row in optimizer] == [row['step'] for row in events] == list(range(26, 51))
    assert all(row['arm'] == 'graft' and row['update_norm'] > 0 for row in optimizer)
    fixed = read(ROOT / 'fixed-metrics.json')['graft_50']
    fixed25 = read(STEP25 / 'fixed-metrics.json')['graft_25']
    assert [(r['qid'], r['tokens']) for r in fixed] == [(r['qid'], r['tokens']) for r in fixed25]
    tokens = sum(row['tokens'] for row in fixed)
    assert len(fixed) == 32 and tokens == 44686
    loss = sum(row['loss_sum'] for row in fixed) / tokens
    loss25 = sum(row['loss_sum'] for row in fixed25) / tokens
    gpu_hours = 4 * sum(row['data']['timing_s/step'] for row in events) / 3600
    answer_tokens = sum(round(64 * row['data']['response_length/mean']) for row in events)
    distance = sum(row['update_norm'] for row in optimizer)
    replay = EVAL / 'answer-budget.json'
    if not replay.is_file():
        subprocess.run([sys.executable, str(EVAL / 'answer_budget.py'), '--tokenizer', BASE,
                        '--group', 'graft_50', str(EVAL), 'graft', '--output', str(replay)], check=True)
    budget = read(replay)
    assert budget['arms']['graft_50']['checks']['stored_correct'] == new['correct']
    report = {'aime': new, 'comparisons': comparisons, 'fixed': fixed, 'fixed_loss': loss,
              'fixed_loss_step25': loss25, 'gpu_hours_steps26_to50': gpu_hours,
              'answer_tokens_steps26_to50': answer_tokens, 'distance_steps26_to50': distance,
              'budget_replay': budget}
    write(ROOT / 'results.json', json.dumps(report, indent=2, allow_nan=False) + '\n')
    lines = ['# Qwen3 2048 Grafting 第 50 步', '',
             '从同组第 25 步四卡检查点恢复模型、优化器和数据加载状态，续训第 26–50 步。重新启动 rollout 进程，采样流随进程重新初始化。',
             '', '| 方法 | AIME | 平均生成 token | 缺答率 | 触顶率 |', '| --- | ---: | ---: | ---: | ---: |']
    for method, aim in [('2048 Grafting @50',new), *((name, row['aime']) for name,row in comparisons.items())]:
        n = aim['total']
        lines.append(f"| {method} | {aim['correct']}/{n} ({aim['correct']/n:.2%}) | {aim['average_tokens']:,.0f} | "
                     f"{aim['missing_boxed_answer']/n:.2%} | {aim['length_capped']/n:.2%} |")
    lines.extend(['', '| 对照 | 第 50 步 Grafting 相减（百分点，95% CI） |', '| --- | ---: |'])
    for name, row in comparisons.items():
        diff = row['paired']
        a, b = diff['ci95']
        lines.append(f"| {name} | {100*diff['delta']:+.2f} [{100*a:+.2f}, {100*b:+.2f}] |")
    lines.extend(['', '区间按年份分层并按题配对。两年各 30 题、每题 12 条，采用相同 Non-thinking 模板和 38,912 token 预算。',
                  '', f'固定前缀 loss 从第 25 步的 {loss25:.6f} 变为第 50 步的 {loss:.6f}。'
                  f'第 26–50 步合计 {gpu_hours:.2f} GPU-hours、{answer_tokens:,} 个训练回答 token，累计参数移动 {distance:.4f}。',
                  '', '[逐题评测与预算回放](results.json) · [固定前缀](fixed-metrics.json) · [训练配置](graft-50/resolved.yaml) · [原始训练日志](graft-50/driver.jsonl)', ''])
    write(ROOT / 'REPORT.md', '\n'.join(lines))


if __name__ == '__main__':
    main()
