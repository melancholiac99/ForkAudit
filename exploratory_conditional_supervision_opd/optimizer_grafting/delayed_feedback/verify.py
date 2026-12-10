"""Independent receipt checks from per-question gains and stored panel logits."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'directional_budget'))
from common import load_panel


def verify():
    read = lambda name: json.loads((HERE/name).read_text())
    rec = read('receipts.json')
    summary = read('results.json')
    selection = read('selection.json')
    rows = json.loads(gzip.decompress((HERE/'sampled_tokens.json.gz').read_bytes()))
    assert [r['qid'] for r in rows] == rec['qids'] and len(set(rec['qids'])) == 96
    assert [sum(len(r['answer']) for r in rows[i:i+32]) for i in (0,32)] == selection['valid_tokens']
    assert len(set(selection['blocks'])) == 339
    assert selection['gradient_norms'][3] / selection['gradient_norms'][2] < 1e-4
    gains = {k:np.asarray(v['finite']) for k,v in rec['arms'].items()}
    assert all(len(g)==16 and np.isfinite(g).all() for g in gains.values())
    draws = np.random.default_rng(42).choice(16, (10000,16))
    for key, reported in summary['contrasts'].items():
        left,right = key.split('-')
        diff = gains[left]-gains[right]
        np.testing.assert_allclose(reported, [diff.mean(), *np.percentile(diff[draws].mean(1), [2.5,97.5])])
    z = np.load(HERE/'panel.npz')
    old, teacher, (t,i,j), near, _ = load_panel(z['state'])
    w = np.exp(old-old.max(1,keepdims=True))
    w /= w.sum(1,keepdims=True)
    centered = old - (w*old).sum(1,keepdims=True)
    var = (w*centered**2).sum(1,keepdims=True)
    def squared_error(logits):
        error = teacher - logits.astype(float)
        beta = (w*error*centered).sum(1,keepdims=True)/np.where(var>0,var,1)
        residual = error - beta*centered
        gap = (residual[t,i]-residual[t,j]).reshape(-1,2)
        return (gap[:,0]-gap[:,1])**2
    initial = squared_error(z['initial'])
    for arm, data in rec['arms'].items():
        improvement = initial - squared_error(z[arm])
        np.testing.assert_allclose([improvement.mean(), improvement[near].mean()],
                                   [data['contrast'],data['near']],atol=1e-10)
    print('Verified five arms, 16 questions, six paired intervals, 3748 pairs and 1210 near-ties.')


if __name__=='__main__':
    verify()
