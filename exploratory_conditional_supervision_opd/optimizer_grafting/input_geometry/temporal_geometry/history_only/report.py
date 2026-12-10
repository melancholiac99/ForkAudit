"""Summarize both prespecified orders, conditional on one frozen student."""
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
data=json.loads((here/'results.json').read_text())
orders=data['orders']
assert len(data['qids'])==len(set(data['qids']))==32
assert sum(data['counts'])==4096
lines=['# Permuting only earlier batches at a fixed student','',
       'Four disjoint groups of four training prompts. Evaluate two orders on the same 32 held prompts. The current input Gram and gradient remain paired. Scales are fitted to a common full-vocabulary KL on the panel.','',
       '|Arm|Forward gain|Reverse gain|','|---|---:|---:|']
for method in orders['forward']['arms']:
    gains=[]
    for item in orders.values():
        arm=item['arms'][method]
        obs=np.asarray(arm['observations'])
        assert obs.shape==(32,4) and np.isfinite(obs).all()
        np.testing.assert_allclose(obs.mean(0)[:2],[arm['gain'],data['target']],rtol=1.01e-6,atol=1e-13)
        gains.append(arm['gain'])
    lines.append(f'|{method}|{gains[0]:.8f}|{gains[1]:.8f}|')
lines+=['','|Order|Matched history compared with|Relative gain|Absolute difference [95% paired interval]|',
        '|---|---|---:|---|']
for order,r in orders.items():
    gains={k:a['gain'] for k,a in r['arms'].items()}
    gains['mean_shuffle']=(gains['shift_plus']+gains['shift_minus'])/2
    for ref,(delta,lo,hi) in r['paired_minus'].items():
        np.testing.assert_allclose(delta,gains['paired']-gains[ref],atol=1e-14)
        lines.append(f'|{order}|{ref}|{delta/gains[ref]:+.2%}|{delta:+.8f} [{lo:+.8f}, {hi:+.8f}]|')
lines+=['','Bootstrap intervals condition on these donor prompts. Both orderings reuse the same held questions. The pseudo-history holds weights fixed; actual training history is evaluated separately at updates 6, 11 and 26.']
(here/'REPORT.md').write_text('\n'.join(lines)+'\n')
