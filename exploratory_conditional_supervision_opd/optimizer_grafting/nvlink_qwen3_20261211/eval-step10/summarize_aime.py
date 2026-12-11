import gzip
import json
import os
from pathlib import Path

import numpy as np

from grade_aime import correct

root = Path(__file__).resolve().parent
expected = {(y,q,s) for y in (2024,2025) for q in range(30) for s in range(12)}
arms = ('adam','graft')
by_arm = {}
for arm in arms:
    rows = {}
    for shard in sorted(root.glob(f'{arm}-[01]-[0-9][0-9][0-9].jsonl.gz')):
        with gzip.open(shard,'rt') as f:
            for line in f:
                record = json.loads(line)
                key = (record['year'],record['question'],record['sample'])
                assert key not in rows
                assert record['seed'] == 1001+record['question']
                assert 0 <= record['length'] == len(record['ids']) <= 38912
                rows[key] = record
    print(arm,len(rows),flush=True)
    if rows.keys() != expected:
        raise SystemExit(f'{arm} incomplete')
    by_arm[arm] = rows
assert all(by_arm['adam'][key]['gold'] == by_arm['graft'][key]['gold'] for key in expected)
rng = np.random.default_rng(42)
all_bootstraps = []
all_deltas = []
result = {}
for year in (2024,2025):
    panel = {}
    for arm in arms:
        values = [by_arm[arm][(year,q,s)] for q in range(30) for s in range(12)]
        counts = np.array([int(correct(r['answer'],r['gold'])) for r in values]).reshape(30,12).sum(axis=1)
        panel[arm] = dict(correct=int(counts.sum()), total=360, per_question=counts.tolist(),
                          avg_tokens=float(np.mean([r['length'] for r in values])),
                          length_capped=sum(r['stop']=='length' for r in values))
    delta = (np.array(panel['graft']['per_question'])-np.array(panel['adam']['per_question']))/12
    bootstrap = delta[rng.integers(30,size=(10000,30))].mean(axis=1)
    all_deltas.append(delta.mean())
    all_bootstraps.append(bootstrap)
    result[year] = dict(**panel, graft_minus_adam=float(delta.mean()),
                        ci95=np.percentile(bootstrap,[2.5,97.5]).tolist())
result['macro'] = dict(**{arm:sum(result[y][arm]['correct'] for y in (2024,2025))/720 for arm in arms},
                       graft_minus_adam=float(np.mean(all_deltas)),
                       ci95=np.percentile(np.mean(all_bootstraps,axis=0),[2.5,97.5]).tolist())
destination = root/'aime-results.json'
partial = destination.with_suffix(f'.{os.getpid()}.partial')
partial.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
partial.replace(destination)
print(json.dumps(result['macro'],indent=2))
