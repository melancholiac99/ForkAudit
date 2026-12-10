"""Rebuild the four-checkpoint report and figure from the archived paired scores."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
STEPS = (5, 10, 25, 50)
METRICS = {'gain': 'Native A objective gain', 'teacher_kl_gain': 'Teacher KL reduction',
           'kl': 'KL(Base || checkpoint)'}
ARMS = {'graft': 'Grafting', 'full': 'Full Gram head'}
rng = np.random.default_rng(42)
draws = rng.integers(32, size=(10000, 32))
records = {}
hashes = {}
reference_ids = None
for step in STEPS:
    path = HERE / f'curve-{step}.json'
    raw = path.read_bytes()
    data = json.loads(raw)
    assert data['step'] == step
    hashes[path.name] = hashlib.sha256(raw).hexdigest()
    scores = {}
    for arm in ARMS:
        rows = data[arm]
        ids = [row['qid'] for row in rows]
        assert len(ids) == len(set(ids)) == 32
        if reference_ids is None:
            reference_ids = ids
        assert ids == reference_ids
        scores[arm] = {k: np.asarray([r[k] for r in rows]) for k in METRICS}
        assert all(np.isfinite(v).all() for v in scores[arm].values())
        assert (scores[arm]['kl'] >= -1e-8).all()
    records[step] = {}
    for key in METRICS:
        delta = scores['full'][key] - scores['graft'][key]
        records[step][key] = {a: float(scores[a][key].mean()) for a in ARMS}
        records[step][key].update(delta=float(delta.mean()),
                                  paired_95=np.quantile(delta[draws].mean(1), [.025, .975]).tolist())
(HERE/'summary.json').write_text(json.dumps(dict(checkpoints=records, sha256=hashes,
    bootstrap_seed=42, bootstrap_draws=len(draws), questions=32),indent=2)+'\n')
plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'opd-trajectory-curves'})
fig, axes = plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
for axis,(key,title) in zip(axes,METRICS.items()):
    for (arm,label),color,marker in zip(ARMS.items(),['#334155','#bd431f'],['o','s']):
        axis.plot(STEPS,[records[s][key][arm] for s in STEPS],label=label,color=color,marker=marker)
    axis.set(title=title,xlabel='Training step',xticks=STEPS)
    axis.grid(axis='y',alpha=.2)
axes[0].legend(frameon=False)
fig.savefig(HERE/'learning_curve.svg',metadata={'Date':None})
plt.close(fig)
lines = ['# Full Gram and Grafting on common prefixes','',
    '![Paired learning curves](learning_curve.svg)','',
    'Each checkpoint is scored on the same 32 diagnostic questions and fixed Base prefixes. Each question has equal weight. The two models followed their own on-policy training trajectories. The Full Gram intervention changes only the output head. Both checkpoints use BF16-rounded weights for FP32 inference. The metrics measure change from the same Base reference.','']
for key,title in METRICS.items():
    lines.extend(['## '+title,'','| Step | Grafting | Full Gram head | Full minus Grafting | Paired 95% interval |',
                  '|---:|---:|---:|---:|---:|'])
    for s in STEPS:
        r=records[s][key]
        lo,hi=r['paired_95']
        lines.append(f"| {s} | {r['graft']:.6f} | {r['full']:.6f} | {r['delta']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |")
    lines.append('')
lines.extend(['Positive native A gain and teacher KL reduction indicate improvement. Base-to-checkpoint KL measures the magnitude of policy change. Pairing is by question and the percentile intervals use 10,000 resamples (seed 42). These pointwise intervals describe variation across this panel. Each method has one training trajectory. AIME and MATH scores require separate generation.','',
    'Run `python summarize.py` with NumPy and Matplotlib to rebuild the figure and tables. The four curve JSON files contain the per-question scores. The parent directory contains the scoring and training code.'])
(HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
