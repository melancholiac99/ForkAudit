"""Recompute all receipt contrasts and the deployed-rule comparison."""
from pathlib import Path
import json
import numpy as np

folder = Path(__file__).resolve().parent
draws = np.random.default_rng(42).integers(32, size=(10000,32))
def interval(values):
    return [values.mean(), *np.quantile(values[draws].mean(axis=1), [.025,.975])]

summary = {}
ids = None
for step in (6,11,26):
    r = json.loads((folder/f'temporal-{step}.json').read_text())
    assert r['step']==step and len(set(r['qids']))==len(r['qids'])==32
    if ids is None:
        ids = r['qids']
    assert ids==r['qids']
    scores = {}
    for name,arm in r['arms'].items():
        x = np.array(arm['observations'])
        assert x.shape==(32,4) and np.isfinite(x).all() and x[:,3].mean()>0
        assert abs(x[:,1].mean()-r['target'])<=max(1e-13,1e-6*r['target'])
        np.testing.assert_allclose(x[:,0].mean(),arm['gain'],rtol=1e-12)
        scores[name] = x[:,0]-(x[:,1]-x[:,1].mean())*x[:,2].mean()/x[:,3].mean()
    for key,stored in r['pairs'].items():
        left,right = key.split('-')
        np.testing.assert_allclose(interval(scores[left]-scores[right]),stored,atol=1e-14,rtol=1e-10)
    scores['mean_shuffle'] = (scores['shift_plus']+scores['shift_minus'])/2
    for right,stored in r['history_paired_minus'].items():
        np.testing.assert_allclose(interval(scores['filter_then_average']-scores[right]),stored,atol=1e-14)
    summary[step] = {f'{a}-{b}':interval(scores[a]-scores[b]) for a,b in [
        ('joint_average','filter_then_average'),('joint_average','deployed'),
        ('filter_then_average','mean_shuffle'),('joint_average','current_current'),
        ('history_current','current_current')]}
(folder/'paired.json').write_text(json.dumps(summary,indent=2)+'\n')
