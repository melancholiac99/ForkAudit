"""Render the archived checkpoint and online comparisons."""
import csv
import json
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
s=json.loads((here/'summary.json').read_text())
with (here/'online.csv').open() as f:
    log=list(csv.DictReader(f))
labels={'adam':'AdamW','graft':'First-generation Grafting','fixed':'Fixed fusion',
        'budget':'Fusion + budget transfer','full_gram':'Full Gram head'}
lines=['# Online loss and final common-prefix loss','',
       'All five training runs have 50 logged updates. The common-prefix comparison freezes Base states, student Top-16 support and teacher advantages on 32 diagnostic questions. The primary endpoint is the negative clipped native A objective averaged over response positions within each question, then averaged over questions. Smaller loss is better.','',
       '## Online loss','', '![Per-step online losses](online.svg)','',
       '| Optimizer | 1 | 5 | 10 | 25 | 50 | Mean of 50 steps |','|---|---:|---:|---:|---:|---:|---:|']
for a,label in labels.items():
    y=[float(r[a]) for r in log]
    lines.append('| '+label+' | '+' | '.join(f'{v:.6f}' for v in [*(y[i-1] for i in (1,5,10,25,50)),mean(y)])+' |')
lines+=['','Online values use the driver field `opd/loss_token_mean`, the negative of `critic/advantages/mean_sum_over_k`. These values are measured on the generating run’s own rollout batch; the mean is an equal-step descriptive mean. The first-step values already differ between the two hardware/run cohorts.','',
        '## Absolute common-prefix loss','', '![Common-prefix checkpoints](fixed_prefix.svg)','',
        '| Step | AdamW | Grafting | Fixed fusion | Fusion + budget | Full Gram head |','|---:|---:|---:|---:|---:|---:|']
for k in ('5','10','25','50'):
    m=s['fixed_loss_means'][k]
    lines.append('| '+k+' | '+' | '.join(f'{m[a]:.6f}' if a in m else '—' for a in labels)+' |')
lines+=['',f"Shared Base loss at step zero is **{s['fixed_loss_means']['0']['base']:.6f}**. Each checkpoint loss subtracts its objective gain over Base from the same per-question Base loss. AdamW has retained steps 25 and 50. The two fusion arms were scored at their requested endpoint only. Connecting segments in the figure join observed checkpoints.",'',
        '## Final paired loss differences','', '| Comparison | Mean loss difference | 95% question interval |','|---|---:|---:|']
for c in ['adam-graft','fixed-graft','budget-graft','budget-fixed']:
    x=s['gain']['differences'][c]
    lo,hi=x['paired_95']
    lines.append(f"| {c} | {-x['mean']:+.6f} | [{-hi:+.6f}, {-lo:+.6f}] |")
lines+=['','Intervals use the same 32 paired question indices and 10,000 percentile resamples with seed 42. The step-50 exported weights for AdamW and both fusion arms were hashed against their accepted task-evaluation receipts. First-generation and Full Gram scores come from the archived four-checkpoint learning curve. `fixed_prefix.csv` includes every scored question.','',
        'Both fusion endpoints have higher common-prefix loss than first-generation Grafting. Their recorded AIME macro point estimates are higher (36.53% and 38.47% versus 35.83%). This is an observed ranking reversal across these runs. The runs have one training seed each; neither this panel nor the online series estimates a causal conversion from loss to AIME points.','',
        'Run `online.py` on the experiment server to extract online metrics. Run `score_endpoint.py fixed budget` and `score_endpoint.py --adam-export PATH adam` to score final checkpoints. For AdamW, merge the original four FSDP shards at each retained step using its training backend; use `adam_midpoint.py PATH` for step 25 and the common Base origin. Run `summarize.py` and `report.py` on the archived observations to regenerate plots and tables.']
(here/'REPORT.md').write_text('\n'.join(lines)+'\n')
