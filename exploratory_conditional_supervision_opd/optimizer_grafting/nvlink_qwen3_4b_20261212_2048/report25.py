"""Render the two completed optimizer comparisons from validated panels."""
from pathlib import Path
import json,os,numpy as np,matplotlib.pyplot as plt
os.chdir(Path(__file__).resolve().parent)
def read(p):return json.loads(Path(p).read_text())
dat=read('comparison25.json')
R=dat['results']; P=dat['paired']
def pct(x):return f'{100*x:.2f}%'
def ci(x):return f"{100*x['delta']:+.2f} [{100*x['ci95'][0]:+.2f}, {100*x['ci95'][1]:+.2f}]"
B={i:read(f'eval-step{i}/paired-budget.json') for i in (10,25)}
arms=['adam','momentum'];titles=['AdamW','Momentum'];colors=['#20659e','#bc5215']
lines=['# Qwen3-4B · AdamW 与 Global Momentum 的 2048 训练对照','',
'## AIME24/25','',
'| 检查点 | AIME24 | AIME25 | Macro | 正确数 | 平均 token | 未提取框答 | 触顶 |',
'|---|---:|---:|---:|---:|---:|---:|---:|']
for key,r in R.items():
    lines.append(f"| {key} | {pct(r['accuracy']['2024'])} | {pct(r['accuracy']['2025'])} | {pct(r['macro'])} | {r['correct']}/720 | {r['average_tokens']:,.0f} | {r['missing']}/720 | {r['capped']}/720 |")
lines+=['','以下差值以百分点计。95% 区间按年份分层、以题配对，每题 12 次采样共同重采样，种子 42，共 10,000 次。区间只包括题目抽样不确定性。','']
for a,b in [('momentum_25','adam_25'),('momentum_10','adam_10'),('adam_25','adam_10'),('momentum_25','momentum_10'),('momentum_25','base_0'),('adam_25','base_0')]:
    lines.append(f"- {a} 减 {b} 为 {ci(P[a+' minus '+b])}。")
sensitivity = dat['same_concurrency_sensitivity']
lines += ['', f"两组均在并发 64 下完成的 46 题中，Momentum 减 AdamW 为 {ci(sensitivity)} 个百分点。该子集剔除了 AdamW 最先落盘的 14 题，题目构成受完成速度影响。"]
lines+=['','![Accuracy and budget curves](comparison25.png)','','## 第 25 步不同推理预算下首次出现正确框答的比例','','从完整回答截取前缀，统计预算内至少出现一次可判正确的完整框答，未追加生成。该指标不保证模型会在该处停止。','','| Token 上限 | AdamW | Momentum | Momentum 减 AdamW 与 95% 区间（百分点） |','|---:|---:|---:|---:|']
for budget,row in B[25].items():
    lines.append(f"| {budget} | {pct(row['adam']['fraction'])} | {pct(row['momentum']['fraction'])} | {ci(row['momentum']['minus_adam'])} |")
lines+=['','## 训练开销与固定前缀','','| 检查点 | GPU 小时 | 训练回答 token | 在线 loss | 32 题固定 loss | 累计位移 | 每单位位移收益 | 熵 | 裁剪前梯度范数 | 峰值分配 GiB |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for key,r in R.items():
    if 'train' not in r:continue
    t=r['train']
    lines.append(f"| {key} | {t['gpu_hours']:.3f} | {t['answer_tokens']:,} | {t['loss']:.6f} | {r['fixed_loss']:.6f} | {t['distance']:.6f} | {r['efficiency']:.6f} | {t['entropy']:.5f} | {t['grad_norm']:.5f} | {t['allocated_gb']:.2f} |")
lines+=['','GPU 小时按各步计时之和乘四卡计算，启动、导出与评测另计。位移分母是每步实际更新 L2 范数之和。熵和梯度取当步在线日志。固定前缀含 44,686 个回答 token，冻结同一份 Base Top-16 与教师信号。','',
'## 协议和范围','',
'学生 Qwen/Qwen3-4B，教师 Keven16/Qwen3-4B-Non-Thinking-RL-Math-Step500。Non-thinking，DAPO-Math-17K，全参数 Student Top-16 OPD，batch 64，每题一条，回答上限 2048，梯度裁剪 1.0。AdamW 使用沿用的 1e−6，未做学习率搜索。Momentum 使用本模型首步校准的固定系数，β=0.9。训练同为四张 A800 80GB。','',
'每年 30 题，每题 12 条，生成上限 38912，温度 0.7，top-p 0.95，BF16，种子 1001 加年内题号。第 10 步两臂并发上限均为 40。第 25 步调整任务时，AdamW 随旧调度器退出，恢复了 14 题 168 条并发 40 的完整回答，其余 552 条与 Momentum 的全部 720 条采用并发 64。抽样参数未变，但不同批次的数值差异可能改变输出。逐题来源见 concurrency25.json。未把提前完成的子集当作正式成绩。','',
'按指令停止 Grafting 评测和吞吐审计。Grafting 训练及固定前缀结果保留，未纳入本次 AIME 比较。教师此前已完成的子集不作为全卷基准。']
Path('REPORT25.md').write_text('\n'.join(lines)+'\n')
fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
for a,label,c in zip(arms,titles,colors):
    series=[R['base_0'],R[a+'_10'],R[a+'_25']]
    for ax,factor,title in zip([axes[0,0],axes[0,1],axes[1,0]],['step','answer_tokens','gpu_hours'],['Training steps','Training response tokens (M)','Training GPU-hours']):
        x=[0]+[r['train'][factor]/(1e6 if factor=='answer_tokens' else 1) for r in series[1:]]
        ax.plot(x,[r['macro']*100 for r in series],'-o',c=c,label=label)
        ax.set_xlabel(title);ax.set_ylabel('AIME macro (%)');ax.set_ylim(0,100)
        if factor=='step':ax.set_xticks(x)
    axes[1,1].plot([int(b) for b in B[25]],[r[a]['fraction']*100 for r in B[25].values()],'-o',c=c,label=label)
axes[1,1].set(xlabel='Test budget (tokens, log scale)',xscale='log',ylabel='Correct box seen by budget (%)',ylim=(0,100))
axes[1,1].set_xticks([512,2048,8192,16384,38912],labels=['512','2k','8k','16k','38k'])
for ax in axes.flat:
    ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
axes[0,0].legend(frameon=False);axes[1,1].set_title('Step 25')
fig.suptitle('Qwen3-4B   /   AIME 2024 + 2025   /   720 samples per checkpoint',fontsize=14)
fig.savefig('comparison25.png',dpi=150)
