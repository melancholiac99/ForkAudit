import json
from pathlib import Path

import numpy as np

long = Path(__file__).resolve().parent
short = long.parent/'qwen3-grafting-gen1-nvlink-20261211-135026'
arms = ('adam','graft')

def load(path):
    return json.loads(path.read_text())

def paired_bootstrap(strata, seed=42):
    rng = np.random.default_rng(seed)
    draws = []
    points = []
    for differences, weights in strata:
        sample = rng.integers(len(weights), size=(10000,len(weights)))
        draws.append(differences[sample].sum(axis=1)/weights[sample].sum(axis=1))
        points.append(differences.sum()/weights.sum())
    return dict(mean=float(np.mean(points)),
                ci95=np.percentile(np.mean(draws,axis=0),[2.5,97.5]).tolist())

results = {}
for length, folder in ((2048, short),(7168,long)):
    entry = results[length] = {}
    for arm in arms:
        rows = [json.loads(line) for line in (folder/f'{arm}-10'/'driver.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rows] == list(range(1,11))
        entry[arm] = [dict(step=r['step'], on_policy_loss=-r['data']['critic/advantages/mean_sum_over_k'],
                      response_tokens=r['data']['response_length/mean'], clip_rate=r['data']['response_length/clip_ratio'],
                      seconds=r['data']['timing_s/step']) for r in rows]
    for name in ('aime','fixed-prefix'):
        entry[name] = load(folder/'eval-step10'/f'{name}-results.json')

fixed = [results[cap]['fixed-prefix']['per_question'] for cap in (2048,7168)]
weights = np.array([x['tokens'] for x in fixed[0]['base']])
keys = [(x['qid'],x['tokens']) for x in fixed[0]['base']]
for panel in fixed:
    assert all([(x['qid'],x['tokens']) for x in panel[a]] == keys for a in (*arms,'base'))
def fixed_delta(panel):
    return np.array([x['loss_sum'] for x in panel['adam']])-np.array([x['loss_sum'] for x in panel['graft']])
results['fixed_loss_gain_interaction'] = paired_bootstrap([(fixed_delta(fixed[1])-fixed_delta(fixed[0]),weights)])
def aime_delta(cap,year):
    panel = results[cap]['aime'][year]
    return (np.array(panel['graft']['per_question'])-np.array(panel['adam']['per_question']))/12
results['aime_gain_interaction'] = paired_bootstrap([
    (aime_delta(7168,y)-aime_delta(2048,y),np.ones(30)) for y in ('2024','2025')
])
(long/'comparison.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
