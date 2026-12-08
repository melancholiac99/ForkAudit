import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
source = here.parent / 'residual_recovery/high_probability_reversals/candidate_scores.npz'
data = np.load(source)
ids, base, questions = data['ids'], data['Base'].astype(float), data['meta'][:, 0]
rank = np.argsort(-base, axis=1, kind='stable')[:, :2]
eligible = base[np.arange(len(base)), rank[:, 1]] - data['base_logZ'] >= np.log(.05)
groups = defaultdict(list)
for row in np.flatnonzero(eligible):
    i, j = sorted(rank[row], key=lambda col: ids[row, col])
    groups[int(ids[row, i]), int(ids[row, j])].append((row, i, j))

rng = np.random.default_rng(42)
pairs = []
for identity in sorted(groups):
    remaining = groups[identity].copy()
    rng.shuffle(remaining)
    while remaining:
        first = remaining.pop(0)
        partner = next((idx for idx, item in enumerate(remaining)
                        if questions[item[0]] != questions[first[0]]), None)
        if partner is None:
            break
        pairs.append((first, remaining.pop(partner)))

row, i, j = np.array(pairs).transpose(2, 0, 1)
assert np.unique(row).size == row.size and np.all(questions[row[:, 0]] != questions[row[:, 1]])
assert np.all(ids[row, i][:, 0] == ids[row, i][:, 1]) and np.all(ids[row, j][:, 0] == ids[row, j][:, 1])
teacher = data['Teacher'].astype(float)
b = base[row, i] - base[row, j]
t = teacher[row, i] - teacher[row, j]
d = t - b
mean = d.mean(axis=1, keepdims=True)
diff = d - mean
assert np.allclose(mean + diff, d) and np.allclose((d*d).sum(), (diff*diff).sum() + 2*(mean*mean).sum())
def accuracy(margin):
    valid = t != 0
    return float(np.mean(((margin*t > 0) + 0.5*(margin == 0))[valid]))

result = dict(seed=42, sha256=hashlib.sha256(source.read_bytes()).hexdigest(), archived=len(base),
              eligible=int(eligible.sum()), pairs=len(row), prompts=int(np.unique(questions[row]).size),
              identities=int(len(set(zip(ids[row,i][:,0], ids[row,j][:,0])))),
              opposite_correction=float(np.mean(d.prod(axis=1)<0)), difference_energy=float((diff**2).sum()/(d**2).sum()),
              rank_accuracy={name:accuracy(x) for name,x in [('base', b),('mean', b+mean),('difference', b+diff)]})
(here/'results.json').write_text(json.dumps(result,indent=2)+'\n')
with (here/'pairs.csv').open('w') as f:
    writer = csv.writer(f)
    writer.writerow(('state_s','state_t','token_i','token_j','base_s','base_t','teacher_s','teacher_t'))
    for k, (s,u) in enumerate(row):
        writer.writerow((*data['state'][[s,u]],ids[s,i[k,0]],ids[s,j[k,0]],*b[k],*t[k]))
