import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
with (root / 'online.csv').open(newline='') as stream:
    rows = list(csv.DictReader(stream))
fig, panels = plt.subplots(2, 2, figsize=(10, 6), layout='constrained', sharex=True)
metrics = (
    ('onpolicy_entropy', 'On-policy full-vocabulary entropy (nats)'),
    ('preclip_grad_norm', 'Gradient L2 norm before clipping'),
    ('update_norm', 'Actual parameter update L2 norm'),
    ('cumulative_path', 'Cumulative parameter path length'),
)
for ax, (key, label) in zip(panels.flat, metrics, strict=True):
    for arm, name, color in [('adam', 'AdamW', '#276085'), ('graft', 'Grafting', '#ae4b2d')]:
        sel = [row for row in rows if row['arm'] == arm]
        ax.plot([int(r['step']) for r in sel], [float(r[key]) for r in sel], color=color, label=name)
    ax.set_title(label, loc='left', fontsize=10)
    ax.grid(alpha=.22)
    ax.set_xticks([1, 10, 20, 30, 40, 50])
panels[0, 1].axhline(1, color='0.5', linestyle=':', linewidth=1, label='Clipping threshold')
panels[0, 1].set_yscale('log')
panels[0, 1].legend(fontsize=8, loc='upper right')
for ax in panels[-1]:
    ax.set_xlabel('Training step')
fig.savefig(root / 'online-curves.png', dpi=170)
