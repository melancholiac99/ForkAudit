import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
data = json.loads((root/'results.json').read_text())
fig, axes = plt.subplots(1,2,figsize=(10,4),sharey=True,layout='constrained')
for ax, (stage, result) in zip(axes,data.items()):
    signals = result['signals']
    x = np.arange(len(signals))
    for field, shift, color, label in [('within',-.12,'#147973','Within trajectory'),
                                       ('between',.12,'#aa4b22','Between trajectories')]:
        v = [r[field] for r in signals.values()]
        se = [r[field+'_mcse'] for r in signals.values()]
        ax.errorbar(x+shift,v,yerr=se,fmt='o',color=color,capsize=3,label=label)
    ax.axhline(1,color='gray',linestyle='--',linewidth=1)
    ax.set_xticks(x,list(signals))
    ax.set_yscale('log')
    ax.grid(axis='y',alpha=.2)
    ax.set_title('Initial student' if stage=='base' else 'Original OPD, step 25')
axes[0].set_ylabel('Energy multiplier (log scale)')
axes[0].legend(frameon=False)
fig.savefig(root/'trajectory_factors.png',dpi=160)
