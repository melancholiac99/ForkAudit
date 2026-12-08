"""Independently reconstruct all reported strict and contrast point estimates from archived scores."""
import csv
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def verify():
    with np.load(HERE/'candidate_scores.npz') as scores:
        data=dict(scores)
    report=json.loads((HERE/'results.json').read_text())
    names=report['questions']
    lookup={(names[q],src,d):i for i,(q,src,d,_) in enumerate(data['meta'])}
    assert len(lookup)==len(data['meta'])
    for label,section in report['tiers'].items():
        tier=float(label)
        if not section['coverage']['retained_matches']:
            continue
        with (HERE/f'matches_{round(tier*100)}pct.csv').open() as f:
            rows=list(csv.DictReader(f))
        gap={a:[] for a in ('Base','Teacher','F','A','M')}
        for r in rows:
            s=lookup[(r['qid'],int(r['archive']),int(r['depth']))]
            i,j=[int(np.flatnonzero(data['ids'][s]==int(r[k])).item()) for k in ('lo','hi')]
            assert np.min(np.exp(data['Base'][s,[i,j]]-data['base_logZ'][s]))>=tier-1e-8
            for a in gap:
                x=data[a][s].astype(float)
                gap[a].append(x[i]-x[j])
        gap={a:np.asarray(x).reshape(-1,2) for a,x in gap.items()}
        assert (gap['Base'].prod(axis=1)>0).all() and (gap['Teacher'][:,0]>np.log(1.25)).all()
        assert (gap['Teacher'][:,1]<-np.log(1.25)).all()
        assert (np.abs(gap['Base']).max(axis=1)<=np.log(1.25)).all()
        assert np.max(abs(np.diff(gap['Base'],axis=1)))<=np.log(1.1)
        teacher=np.diff(gap['Teacher']-gap['Base'],axis=1)
        for a,x in gap.items():
            d=x-gap['Base']
            expected=section['arms'][a]['metrics']
            np.testing.assert_allclose(np.mean((d[:,0]>0)&(d[:,1]<0)),expected['strict']['value'])
            np.testing.assert_allclose(1-np.sum((np.diff(d,axis=1)-teacher)**2)/np.sum(teacher**2),
                                       expected['raw_recovery']['value'],atol=1e-12)
    print('Archived-endpoint checks passed.')


if __name__=='__main__':
    verify()
