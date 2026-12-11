"""Produce a standalone report as soon as one 720-answer AIME panel is complete."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from metrics import compare, panel

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
OLD = RUNS / 'qwen3-grafting-gen1-nvlink-20261211-135026'
SHORT = RUNS / 'qwen3-grafting-gen1-nvlink-2048-step25'
LONG = RUNS / 'qwen3-grafting-gen1-nvlink-7168'
GRAFT = RUNS / 'qwen3-grafting-gen1-nvlink-2048-graft50'
TOKENIZER = '/root/data/forkaudit/assets/models/Qwen3-1.7B-boot'


def write(path, content):
    temp = path.with_suffix('.writing')
    temp.write_text(content)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=('momentum','graft'))
    parser.add_argument('step', type=int, choices=(10,25,50))
    args = parser.parse_args()
    assert args.arm == 'momentum' or args.step == 50
    run = ROOT if args.arm == 'momentum' else GRAFT
    ev = run / f'eval-step{args.step}'
    score, counts, keys = panel(ev, args.arm)
    assert score['total'] == 720 and score['correct'] == json.loads((ev/'aime-results.json').read_text())['correct']
    references = [('Base', LONG/'answer-budget/base-eval', 'base')]
    if args.arm == 'graft':
        references.extend([('2048 Grafting @25', SHORT/'eval-step25','graft'),
                           ('7168 Grafting @50', LONG/'eval-step50','graft')])
    elif args.step in (10,25):
        directory = OLD if args.step == 10 else SHORT
        references.extend([(f'2048 AdamW @{args.step}', directory/f'eval-step{args.step}', 'adam'),
                           (f'2048 Grafting @{args.step}', directory/f'eval-step{args.step}', 'graft')])
    elif (GRAFT/'eval-step50/aime-results.json').is_file():
        references.append(('2048 Grafting @50',GRAFT/'eval-step50','graft'))
    fixed = json.loads((run/'fixed-metrics.json').read_text())[f'{args.arm}_{args.step}']
    positions = sum(row['tokens'] for row in fixed)
    assert len(fixed) == 32 and positions == 44686
    loss = sum(row['loss_sum'] for row in fixed)/positions
    name = 'Momentum' if args.arm == 'momentum' else 'Grafting'
    lines=[f'# Qwen3 2048 {name} 第 {args.step} 步长预算 AIME','',
           f"正确 {score['correct']}/720（{score['correct']/720:.2%}），平均推理 {score['average_tokens']:,.0f} token。"
           f"缺答率 {score['missing_boxed_answer']/720:.2%}，触顶率 {score['length_capped']/720:.2%}，固定前缀 loss {loss:.6f}。",
           '', '| 对照 | 准确率 | 差值（百分点，95% 配对区间） |','| --- | ---: | ---: |']
    comparisons={}
    for label, directory, arm in references:
        other, other_counts, other_keys = panel(directory,arm)
        assert other_keys == keys
        difference = compare(counts,other_counts)
        lo,hi = difference['ci95']
        lines.append(f"| {label} | {other['correct']/720:.2%} | {100*difference['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] |")
        comparisons[label]={'accuracy':other['correct']/720,**difference}
    replay=ev/'answer-budget.json'
    group='graft_50' if args.arm=='graft' else f'momentum{args.step}'
    if not replay.is_file():
        subprocess.run([sys.executable,str(ROOT/'eval-step10/answer_budget.py'),'--tokenizer',TOKENIZER,
                        '--group',group,str(ev),args.arm,'--output',str(replay)],check=True)
    budgets=json.loads(replay.read_text())
    result=budgets['arms'][group]
    assert result['checks']['stored_correct']==score['correct']
    lines.extend(['','两年各 30 题，每题 12 条，Non-thinking，temperature 0.7，top-p 0.95，上限 38,912 token。'
                  '95% 区间按年份分层、按题配对。','',
                  '| 推理预算 | 至此首次出现正确框 |','| ---: | ---: |'])
    for i,b in enumerate(budgets['budgets']):
        if b in (4096,8192,16384,38912):
            lines.append(f"| {b:,} | {result['counts']['ever_correct_box'][i]/720:.2%} |")
    lines.extend(['','[逐题评测](aime-results.json) · [配对差异](paired-results.json) · [预算回放](answer-budget.json)',''])
    write(ev/'paired-results.json',json.dumps(comparisons,indent=2,allow_nan=False)+'\n')
    write(ev/'EVALUATION.md','\n'.join(lines))


if __name__=='__main__':
    main()
