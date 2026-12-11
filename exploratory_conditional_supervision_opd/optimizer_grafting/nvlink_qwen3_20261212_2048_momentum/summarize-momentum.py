"""Aggregate the three registered Momentum checkpoints and paired Qwen3 comparisons."""

from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys

from metrics import compare, panel

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent/'qwen3-grafting-gen1-nvlink-7168'/'answer-budget/base-eval'
REFERENCE = ROOT.parent/'qwen3-grafting-gen1-nvlink-20261211-135026'
SAME25 = ROOT.parent/'qwen3-grafting-gen1-nvlink-2048-step25'
STEPS = (10,25,50)
ARMS = ('adam','graft')


def load(path):
    return json.loads(path.read_text())


def atomic(path, content):
    tmp=path.with_suffix('.writing')
    tmp.write_text(content)
    tmp.replace(path)


def summarize():
    training=ROOT/'momentum-50'
    raw=[json.loads(s) for s in (training/'driver.jsonl').read_text().splitlines()]
    log=[r for r in raw if 'actor/grad_norm' in r['data']]
    receipts=[json.loads(s) for s in (training/'optimizer.jsonl').read_text().splitlines()]
    assert [r['step'] for r in log]==[r['step'] for r in receipts]==list(range(1,51))
    alpha=receipts[0]['alpha']
    assert all(r['alpha']==alpha and r['beta']==0.9 for r in receipts)
    marker=re.search(r'^([^ ]+) Starting 50-step', (ROOT/'train-controller.log').read_text(), re.M)
    started=datetime.fromisoformat(marker[1]).timestamp()
    movement, tokens, duration=0.,0,0.
    steps=[]
    for row,receipt in zip(log,receipts,strict=True):
        d=row['data']
        movement+=receipt['update_norm']
        tokens+=round(64*d['response_length/mean'])
        duration+=d['timing_s/step']
        steps.append(dict(step=row['step'],response_mean_tokens=d['response_length/mean'],
                          rollout_cap_rate=d['response_length/clip_ratio'],
                          online_loss=-d['critic/advantages/mean_sum_over_k'],
                          update_norm=receipt['update_norm'],cumulative_move=movement,
                          cumulative_train_response_tokens=tokens,
                          cumulative_step_gpu_hours=4*duration/3600))
    base, _, gold=panel(BASE,'base')
    fixed=load(ROOT/'fixed-metrics.json')
    old_fixed=load(REFERENCE/'eval-step10/fixed-prefix-results.json')['per_question']
    def loss(rows):
        n=sum(x['tokens'] for x in rows)
        assert n==44686 and len(rows)==32
        return sum(x['loss_sum'] for x in rows)/n
    fixed_base=loss(fixed['base'])
    reference={}
    reference_counts={}
    for name in ARMS:
        r, c, gold_ref=panel(REFERENCE/'eval-step10',name)
        assert gold_ref==gold
        r['fixed_loss']=loss(old_fixed[name])
        reference[f'{name}10']=r
        reference_counts[f'{name}10']=c
        r,c,gold_ref=panel(SAME25/'eval-step25',name)
        assert gold_ref==gold
        r['fixed_loss']=loss(load(SAME25/'fixed-metrics.json')[f'{name}_25'])
        reference[f'{name}25']=r
        reference_counts[f'{name}25']=c
    track={}
    for step in STEPS:
        directory=ROOT/f'eval-step{step}'
        row,n,keys=panel(directory,'momentum')
        assert keys==gold and row['correct']==load(directory/'aime-results.json')['correct']
        row['fixed_loss']=loss(fixed[f'momentum_{step}'])
        row['training']=steps[step-1]
        cp=training/'checkpoints'/f'global_step_{step}'/'data.pt'
        row['allocated_gpu_hours_to_save']=4*(cp.stat().st_mtime-started)/3600
        row['paired']= {name:compare(n,counts) for name,counts in reference_counts.items()
                         if name.endswith('10') or step==25}
        track[str(step)]=row
    return dict(base=base,base_fixed_loss=fixed_base,references=reference,checkpoints=track,
                online=steps,calibration=receipts[0],checkpoints_verified=load(ROOT/'checkpoint-verification.json'))


def pct(n):
    return f'{n/720:.2%}'


def delta(entry):
    lo,hi=entry['ci95']
    return f"{100*entry['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"


def report(res,replay):
    lines=[
        '# Qwen3-1.7B 2048 Momentum SGD · 10、25、50 步',
        '',
        '唯一新增训练组从共同 Base 出发，沿用 Student Top-16 完整 A、原数据顺序、64 × 1、2048 token 和四卡 FSDP。优化器只保存 FP32 一阶矩与步号，β 为 0.9，沿用原梯度裁剪和解耦衰减。首步用同一裁剪后梯度的 Adam 自适应更新范数校准 α，校准后全程固定。',
        '',
    ]
    cal=res['calibration']
    lines.append(f"固定 α 为 `{cal['alpha']:.10g}`。首步 Adam 自适应目标范数为 {cal['first_adam_adaptive_norm']:.8f}，Momentum 实际位移为 {cal['update_norm']:.8f}。")
    lines.extend(['','## 长预算 AIME','',
                  '| 方法与训练步 | 正确数 / 720 | 准确率 | 平均推理 token | 触顶率 | 固定前缀完整 A loss |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |'])
    r=res['base']
    lines.append(f"| Base | {r['correct']} | {pct(r['correct'])} | {r['average_tokens']:,.0f} | {pct(r['length_capped'])} | {res['base_fixed_loss']:.6f} |")
    for label,data in list(res['references'].items())+list(res['checkpoints'].items()):
        name=('AdamW '+label.removeprefix('adam') if label.startswith('adam') else
              'Grafting '+label.removeprefix('graft') if label.startswith('graft') else 'Momentum '+label)
        lines.append(f"| {name} | {data['correct']} | {pct(data['correct'])} | {data['average_tokens']:,.0f} | {pct(data['length_capped'])} | {data['fixed_loss']:.6f} |")
    lines.extend(['','| Momentum 步数 | 检查点对照 | 准确率差（百分点，95% 配对区间） |','| ---: | --- | ---: |'])
    for step,row in res['checkpoints'].items():
        for ref,d in row['paired'].items():
            name='AdamW '+ref.removeprefix('adam') if ref.startswith('adam') else 'Grafting '+ref.removeprefix('graft')
            lines.append(f"| {step} | {name} | {delta(d)} |")
    lines.extend(['','同一 Non-thinking 模板评 AIME 2024 和 2025 各 30 题，每题 12 条，temperature 0.7、top-p 0.95、上限 38,912 token。区间按年分层、按题配对，条件于本次训练种子。',
                  '', '## 训练资源与移动量','',
                  '| Momentum 步数 | 占用 GPU-hours | 累计回答 token | 累计参数移动 | 当步在线 loss |',
                  '| ---: | ---: | ---: | ---: | ---: |'])
    for step,row in res['checkpoints'].items():
        t=row['training']
        lines.append(f"| {step} | {row['allocated_gpu_hours_to_save']:.2f} | {t['cumulative_train_response_tokens']:,} | {t['cumulative_move']:.6f} | {t['online_loss']:.6f} |")
    lines.extend(['', '占用 GPU-hours 含初始化与检查点保存，AIME 评测另计。移动量为各步实际 L2 位移的和。',
                  '', '## 现有回答的首次正确出框','',
                  '| 生成预算 | Momentum 10 | Momentum 25 | Momentum 50 |',
                  '| ---: | ---: | ---: | ---: |'])
    for i,b in enumerate(replay['budgets']):
        vals=[pct(replay['arms'][f'momentum{s}']['counts']['ever_correct_box'][i]) for s in STEPS]
        lines.append('| '+' | '.join([f'{b:,}',*vals])+' |')
    lines.extend(['','[逐题结果与逐步训练指标](results.json) · [预算回放](answer-budget.json) · [配置](momentum-50/resolved.yaml) · [原始训练日志](momentum-50/driver.jsonl) · [优化器回执](momentum-50/optimizer.jsonl) · [检查点校验](checkpoint-verification.json)',''])
    return '\n'.join(lines)


if __name__=='__main__':
    verification=ROOT/'checkpoint-verification.json'
    if not verification.is_file():
        subprocess.run(['/root/data/forkaudit/runtime/qwen3-cu128/bin/python',
                        str(ROOT/'verify-checkpoints.py')],check=True)
    result=summarize()
    output=ROOT/'answer-budget.json'
    if not output.is_file():
        args=[]
        for step in STEPS:
            args.extend(['--group',f'momentum{step}',str(ROOT/f'eval-step{step}'),'momentum'])
        subprocess.run([sys.executable,str(ROOT/'eval-step10/answer_budget.py'),
                        '--tokenizer','/root/data/forkaudit/assets/models/Qwen3-1.7B-boot',
                        *args,'--output',str(output)],check=True)
    replay=load(output)
    for step in STEPS:
        row=replay['arms'][f'momentum{step}']
        assert row['checks']['stored_correct']==result['checkpoints'][str(step)]['correct']
    atomic(ROOT/'results.json',json.dumps(result,indent=2,allow_nan=False)+'\n')
    atomic(ROOT/'REPORT.md',report(result,replay))
