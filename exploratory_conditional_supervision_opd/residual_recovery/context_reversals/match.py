"""Define matched reversals using Base and Teacher alone."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CLOSE = np.log(1.25)
CALIPER = np.log(1.10)
ARMS = ('Base', 'Teacher', 'A', 'F', 'M', 'R', 'C', 'G')


def load_scores():
    manifest = json.loads((ROOT/'manifest.json').read_text())
    data = {}
    for arm in ARMS:
        path = ROOT/f'{arm}.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['checkpoints'][arm]['scores_sha256']
        with np.load(path) as archive:
            data[arm] = {k: archive[k] for k in ('ids','qid','bf16','fp32')}
        if arm != 'Base':
            for k in ('ids','qid'):
                np.testing.assert_array_equal(data[arm][k], data['Base'][k])
    return data


def pair_rows(data):
    ids = data['Base']['ids'].reshape(-1,16)
    l, r = np.triu_indices(16,1)
    lower = ids[:,l] < ids[:,r]
    i = np.where(lower,l,r)
    j = np.where(lower,r,l)
    row = np.arange(len(ids))[:,None]
    def gaps(arm):
        z = data[arm]['fp32'].reshape(-1,16).astype(float)
        return z[row,i] - z[row,j]
    b,t = gaps('Base'),gaps('Teacher')
    mask = (abs(b) <= CLOSE) & (b != 0)
    state, pair = np.nonzero(mask)
    i,j = i[mask],j[mask]
    return dict(s=state, i=i, j=j, lo=ids[state,i], hi=ids[state,j],
                b=b[mask], t=t[mask], q=state//64)


def match(rows, strong=True):
    b,t = rows['b'], rows['t']
    allowed = (t*(t-b)>0) & (abs(t)> (CLOSE if strong else 0))
    buckets=defaultdict(list)
    for n in np.flatnonzero(allowed):
        buckets[(int(rows['lo'][n]),int(rows['hi'][n]),int(np.sign(b[n])))].append(n)
    # The same dyad/identity may appear in either Base-sign bucket.
    best={}
    n_edges=0
    for (lo,hi,sign), idx in buckets.items():
        idx=np.asarray(idx)
        neg=idx[t[idx]<0]
        for p in idx[t[idx]>0]:
            candidates=neg[(rows['q'][neg]!=rows['q'][p]) & (abs(b[neg]-b[p])<=CALIPER)]
            for n in candidates:
                n_edges+=1
                qp,qn=int(rows['q'][p]),int(rows['q'][n])
                key=(lo,hi,min(qp,qn),max(qp,qn))
                tie=(abs(b[p]-b[n]),rows['s'][p],rows['s'][n])
                if key not in best or tie<best[key][0]:
                    best[key]=(tie,int(p),int(n))
    ordered=[best[key] for key in sorted(best)]
    return (np.asarray([v[1] for v in ordered],dtype=int),
            np.asarray([v[2] for v in ordered],dtype=int),
            dict(close_nonzero_events=len(b),teacher_eligible_events=int(allowed.sum()),
                 all_eligible_edges=n_edges,retained_matches=len(best)))
