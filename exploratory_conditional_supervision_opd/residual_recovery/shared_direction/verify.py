"""Independently recompute the primary additive finding from named per-half JVPs."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
HIGH=HERE.parent/'high_probability_reversals'


def verify(arm):
    with (HIGH/'matches_5pct.csv').open() as f: events=list(csv.DictReader(f))
    with (HIGH/'local_support/per_match.csv').open() as f:
        chosen=[int(r['parent_match']) for r in csv.DictReader(f) if r['A_both_support']=='1' and r['F_n_support']=='0']
    data=np.load(HIGH/'candidate_scores.npz')
    qs=json.loads((HIGH/'results.json').read_text())['questions']
    files={a:np.load(HERE/f'{a}.npz') for a in ('A0','A1',arm+'0',arm+'1')}
    state=files['A0']['state']
    meta=data['meta'][state]; ids=data['ids'][state]
    lookup={(qs[q],s,d):i for i,(q,s,d,_) in enumerate(meta)}
    y={a:np.zeros(len(chosen)) for a in files}
    vectors={a:f['pairs'] for a,f in files.items()}
    for k,match in enumerate(chosen):
        for j,sign in [(2*match,1),(2*match+1,-1)]:
            r=events[j]; idx=lookup[r['qid'],int(r['archive']),int(r['depth'])]
            lo,hi=[np.flatnonzero(ids[idx]==int(r[v])).item() for v in ('lo','hi')]
            for a,vec in vectors.items(): y[a][k]+=sign*(float(vec[idx,lo])-float(vec[idx,hi]))/2
    c=[json.loads((HERE/f'{arm}{i}_checks.json').read_text())['checks']['coefficient'] for i in (0,1)]
    signal={arm:y[arm+'0']+y[arm+'1'],'parallel':c[0]*y['A1']+c[1]*y['A0']}
    signal['perp']=signal[arm]-signal['parallel']
    result=json.loads((HERE/('results.json' if arm=='F' else f'results_{arm}.json')).read_text())['pairs']['primary']
    assert result['matches']==748
    for k,v in signal.items():
        np.testing.assert_allclose(v.mean(),result['signals']['sum'][k]['signed']['value'],rtol=1e-7,atol=1e-7)
    return {k:float(v.mean()) for k,v in signal.items()}


if __name__=='__main__':
    import sys
    for arm in sys.argv[1:] or ['F']: print(arm,verify(arm))
