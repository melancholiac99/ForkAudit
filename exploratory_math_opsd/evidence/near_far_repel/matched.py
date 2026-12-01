"""Restrict archived positional sums to the same 100 questions and content mask."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/data/ForkAudit/math-opsd/run')
ids=json.loads((HERE.parent/'orthogonality_probe/inputs.json').read_text())['questions']
cut=json.loads((HERE.parent/'stop_decomposition/results.json').read_text())['content_u80']
sums=defaultdict(lambda:np.zeros(2))
positions=0
for idx in ids:
    with np.load(ROOT/f'stop-decomposition-v1/{idx}.npz') as m:
        count=int(((m['p']<.01)&(m['u']>=cut)).sum())
    positions+=count
    traj=np.load(ROOT/f'decision-projector-v1/traj-{idx}.npy')
    assert traj.shape==(5,3)
    for i,name in enumerate(('B','R@25','R@50','R@75','R@100')):
        sums[name]+=traj[i,[2,1]]
    for arm,step in [('R-extension',200),('R-lambda15',100)]:
        with np.load(ROOT/f'cond-kl/endpoint200/{arm}/fixed-{idx}.npz') as z:
            assert z['counts'][0,1]==count
            sums[f'{arm}@{step}']+=z['sums'][0,1,1,[4,2]]
table={name:dict(entropy=e/positions,teacher_top1_agreement=t/positions) for name,(e,t) in sums.items()}
(HERE/'matched_references.json').write_text(json.dumps(dict(questions=ids,content_positions=positions,metrics=table),indent=2)+'\n')
print(positions,table)
