"""Rebuild the 50-step tables and plot from the numerical logs and common-prefix scores."""
import csv
import gzip
import io
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent
reference = out.parents[1]/'gen2_training/fixed_prefix_endpoint'
with gzip.open(out/'driver.jsonl.gz', 'rt') as f:
    log = [json.loads(x) for x in f]
assert [row['step'] for row in log] == list(range(1, 51))
with (reference/'online.csv').open() as f:
    hist = {int(r['step']): r for r in csv.DictReader(f)}
with (reference/'fixed_prefix.csv').open() as f:
    scores = list(csv.DictReader(f))
base = {r['qid']: float(r['loss']) for r in scores if r['arm'] == 'base'}
fixed = {}
for r in scores:
    if r['arm'] in ('adam','graft','base'):
        fixed.setdefault((int(r['step']), r['arm']), []).append(float(r['loss']))
fields = {'online_loss':'opd/loss_token_mean', 'student_entropy':'actor/entropy', 'teacher_entropy':'teacher/entropy',
          'grad_norm':'actor/grad_norm', 'parameter_move':'selfrl/parameter_move_l2', 'response_tokens':'selfrl/response_tokens',
          'total_tokens':'perf/total_num_tokens', 'mean_response_length':'selfrl/length','natural_eos_rate':'selfrl/natural_eos',
          'cap_without_eos_rate':'selfrl/cap_without_eos','step_seconds':'timing_s/step','rollout_seconds':'timing_s/gen',
          'actor_update_seconds':'timing_s/update_actor','peak_allocated_bytes':'selfrl/peak_allocated_bytes'}
rows = []
hours = total_move = 0.0
tokens = 0
for row in log:
    s = row['step']
    vals = {k:row['data'][v] for k,v in fields.items()}
    assert all(math.isfinite(v) for v in vals.values())
    hours += vals['step_seconds'] * 4/3600
    tokens += vals['response_tokens']
    total_move += vals['parameter_move']
    rows.append(dict(step=s, **vals, cumulative_training_gpu_hours=hours, cumulative_response_tokens=tokens,
                     cumulative_move=total_move, adam_online_loss=hist[s]['adam'], graft_online_loss=hist[s]['graft']))
with (out/'training_metrics.csv').open('w') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
with (out/'fixed_prefix.csv').open('w') as f:
    w = csv.writer(f)
    w.writerow(['step','qid','base_loss','momentum_gain','momentum_loss','grafting_loss','momentum_kl_from_base'])
    for s in (10,25,50):
        data = json.loads((out/f'fixed{s}.json').read_text())
        m,g = data['global_momentum'], data['graft']
        assert len(m) == len(base) == 32 and [x['qid'] for x in m] == [x['qid'] for x in g] and {x['qid'] for x in m} == base.keys()
        ls = []
        for x,y in zip(m,g,strict=True):
            b = base[x['qid']]
            ls.append(b-x['gain'])
            w.writerow([s,x['qid'],b,x['gain'],ls[-1],b-y['gain'],x['kl']])
        assert abs(mean(base[x['qid']]-x['gain'] for x in g)-mean(fixed[s,'graft'])) < 1e-7
        fixed[s,'momentum'] = ls
fig, axes = plt.subplots(2,2,figsize=(10,7))
for arm,label,color in [('adam','AdamW','#6a7280'),('graft','Grafting','#00718c'),('momentum','Global Momentum','#ba4b22')]:
    ax = axes[0,0]
    ax.plot(range(1,51),[float(r['online_loss' if arm=='momentum' else arm+'_online_loss']) for r in rows],label=label,color=color)
    points = [(0,mean(base.values()))]+sorted((s,mean(v)) for (s,a),v in fixed.items() if a==arm)
    axes[0,1].plot(*zip(*points),'.-',color=color,label=label)
axes[0,0].legend()
axes[0,0].set_title('Online OPD loss')
axes[0,1].set_title('Common-prefix loss (observed checkpoints)')
for ax,key,title in [(axes[1,0],'student_entropy','Student entropy on rollout'),(axes[1,1],'grad_norm','Pre-clip gradient norm')]:
    ax.plot(range(1,51),[r[key] for r in rows],color='#ba4b22')
    ax.set_title(title)
for ax in axes.flat:
    ax.set_xlabel('Training step')
    ax.grid(alpha=.2)
fig.tight_layout()
fig.savefig(out/'training_curves.png',dpi=145)
report = ['# Global Momentum 正式训练指标','',
          '全新 Base 轨迹，50 步，4 张 A100，batch 64，每题一次 rollout，回答上限 2048 tokens。使用 pilot 的固定动量系数 0.03580536326799765。','',
          '| 步数 | 在线 loss | 固定前缀 Momentum | 固定前缀 Grafting | 固定前缀 AdamW |',
          '|---:|---:|---:|---:|---:|']
for s in (10,25,50):
    adam = f"{mean(fixed[s,'adam']):.6f}" if (s,'adam') in fixed else '—'
    report.append(f"| {s} | {rows[s-1]['online_loss']:.6f} | {mean(fixed[s,'momentum']):.6f} | {mean(fixed[s,'graft']):.6f} | {adam} |")
report.extend(['',f'累计 {tokens:,} 个回答 token，训练步耗时折合 {hours:.3f} GPU-hours。计算按每步记录的时间乘以 4 张卡，排除独立评测及步外初始化。累计实际参数位移路径长度为 {total_move:.6f}。','',
               '在线 loss 在各方法自身轨迹上测量。固定前缀 loss 按相同 32 道题等权，以同题 Base loss 减去冻结 Top16 目标改善量。曲线连线连接已测检查点。熵与梯度范数来自原生训练日志。','',
               '![训练与固定前缀曲线](training_curves.png)','',
               '[逐步指标](training_metrics.csv) · [逐题固定前缀](fixed_prefix.csv) · [完整数值日志](driver.jsonl.gz) · [启动配置](config.json) · [第 10 步动量加载回执](restore-check10.json)'])
(out/'METRICS.md').write_text('\n'.join(report)+'\n')
