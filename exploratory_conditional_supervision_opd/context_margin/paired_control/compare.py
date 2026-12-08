import hashlib
import json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
csv = here.parent / 'pairs.csv'
p = np.genfromtxt(csv, delimiter=',', names=True)
b = np.column_stack((p['base_s'], p['base_t']))
t = np.column_stack((p['teacher_s'], p['teacher_t']))
d = t - b
m = d.mean(axis=1, keepdims=True)
u = d - m
assert np.allclose(u[:, 0], -u[:, 1])
src = here.parents[1] / 'residual_recovery/high_probability_reversals/candidate_scores.npz'
with np.load(src) as f:
    prompt = dict(zip(f['state'], f['meta'][:, 0]))
dyads = np.sort([[prompt[a], prompt[c]] for a,c in zip(p['state_s'], p['state_t'])], axis=1)
keys, group = np.unique(dyads, axis=0, return_inverse=True)
assert (keys[:, 0] != keys[:, 1]).all()
n = int(keys.max())+1
counts = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=10000)
weights = counts[:, keys[:, 0]] * counts[:, keys[:, 1]]
def metrics(z):
    return np.stack(((z*t>0).all(axis=1), ((z*t>0)+.5*(z==0)).mean(axis=1),
                     ((z-b)*np.sign(t)>0).all(axis=1)), axis=1)
scores = {k:metrics(z) for k,z in [('base',b),('mean',b+m),('diff',b+u)]}
scores['random_assignment'] = (scores['diff']+metrics(b-u))/2
prod = t.prod(axis=1)
result = {}
for label, mask in [('strict_all',prod!=0),('opposite',prod<0),('same',prod>0),
                    ('opposite_base_same',(prod<0)&(b.prod(axis=1)>0))]:
    block = dict(n=int(mask.sum()), scores={k:v[mask].mean(axis=0).tolist() for k,v in scores.items()})
    denominator = weights @ np.bincount(group[mask], minlength=len(keys))
    intervals = {}
    for arm in ['mean','random_assignment']:
        diff = (scores['diff']-scores[arm])[mask,0]
        sums = np.bincount(group[mask],diff,minlength=len(keys))
        boots = (weights @ sums)[denominator>0]/denominator[denominator>0]
        intervals[arm]=[float(diff.mean()), *np.quantile(boots,[.025,.975]).tolist()]
    block['diff_minus_control_both_correct']=intervals
    result[label]=block
out=dict(input_sha256=hashlib.sha256(csv.read_bytes()).hexdigest(),teacher_ties=int((prod==0).sum()),
         score_columns=['both_correct','endpoint_correct','both_move_toward_teacher_choice'],strata=result)
(here/'results.json').write_text(json.dumps(out,indent=2)+'\n')
for name,v in result.items():
    print(name,v['n'],{a:[round(100*x,2) for x in s] for a,s in v['scores'].items()},v['diff_minus_control_both_correct'])
