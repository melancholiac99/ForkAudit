"""Verify all paired rows and aggregate at the registered generation budgets."""
import json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
out = Path('/mnt/data5/ForkAudit/cross-supervision-subspaces/long_budget')
manifest = json.loads((here/'manifest.json').read_text())
ids, arms, budgets = (manifest[k] for k in ('ids','arms','budgets'))
import sys
cap16 = "--cap16" in sys.argv
if cap16:
    out = out / "cap16"
    budgets = budgets[:2]
bootstrap = np.random.default_rng(42).integers(0,len(ids),(10000,len(ids)))
rows = {}
for i in ids:
    for arm in arms:
        r = json.loads((out/f'{arm}-{i}.json').read_text())
        assert (r['arm'],r['id']) == (arm,i)
        assert r['prompt'] == rows.get((arms[0],i),r)['prompt']
        assert len(r['tokens']) <= max(budgets) and (r['stopped'] or len(r['tokens']) == max(budgets))
        assert len(r['correct']) == len(r['answers']) == len(budgets)
        rows[arm,i] = r
result = {}
for j,b in enumerate(budgets):
    counts, pairs, correctness = {}, {}, {}
    for arm in arms:
        data = [rows[arm,i] for i in ids]
        ok = np.array([int(r['correct'][j]) for r in data])
        correctness[arm] = ok
        counts[arm] = dict(correct=int(ok.sum()), missing=sum(not r['answers'][j] for r in data),
                           capped=sum(len(r['tokens'])>b or (len(r['tokens'])==b and not r['stopped']) for r in data))
    for ref in ('oracle','nativeA'):
        d = correctness['G_matched']-correctness[ref]
        pairs[ref] = dict(g_only=int((d==1).sum()),ref_only=int((d==-1).sum()),delta=d.mean(),
                          ci=np.quantile(d[bootstrap].mean(axis=1),[.025,.975]).tolist())
    result[b] = dict(counts=counts, g_minus_reference=pairs)
(here/('results16.json' if cap16 else 'results.json')).write_text(json.dumps(result,indent=2)+'\n')
