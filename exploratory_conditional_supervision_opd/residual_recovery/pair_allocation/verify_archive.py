"""Recheck out-of-fold picks and joint endpoint using only the published tables."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from design import ARMS,FEATURES,fit

HERE=Path(__file__).resolve().parent

def main():
    lock=json.loads((HERE/"locked_choices.json").read_text())
    assert lock["deployable_file_sha256"]==hashlib.sha256((HERE/"deployable_choices.json").read_bytes()).hexdigest()
    with np.load(HERE/"audit.npz") as archive:
        single,x,p=archive["single"],archive["features"],archive["panel"]
    with (HERE/"prompt_results.csv").open() as f:
        prompts={(int(row["q"]),row["arm"]):row for row in csv.DictReader(f)}
    folds=lock["folds"]
    reports=json.loads((HERE/"results.json").read_text())
    assert set(folds[0]).isdisjoint(folds[1])
    assert set(lock["donors"]).isdisjoint(folds[0]+folds[1])
    assert len(single)==reports["pairs"] and np.isfinite(p).all()
    for test_id,qs in enumerate(folds):
        train=single[:,0]!=test_id
        groups=[]
        for q,t in np.unique(single[train][:,[1,3]],axis=0):
            take=train&(single[:,1]==q)&(single[:,3]==t)
            groups.append((x[take],single[take,-1]))
        assert len(groups)==56
        beta={name:fit(groups,n) for name,n in FEATURES.items()}
        for q in qs:
            chosen=lock["choices"][str(q)]
            sp=single[:,1]==q
            steps=np.unique(single[sp,3])
            assert len(steps)==2
            for step,t in enumerate(steps):
                idx=np.flatnonzero(sp&(single[:,3]==t))
                for name,n in FEATURES.items():
                    pick=idx[np.argmax(x[idx,:n]@beta[name])]
                    assert single[pick,2]==chosen[name][step]
                assert single[idx[np.argmax(single[idx,-1])],2]==chosen["Oracle"][step]
            qpanel=p[p[:,1]==q]
            for n,name in enumerate(ARMS):
                values=[qpanel[qpanel[:,2]==t,7+n].mean() for t in steps]
                assert np.isclose(np.mean(values),float(prompts[q,name]["panel"]))
    print(f'Verified {len(single)} single-repair labels, all held-out choices and {len(prompts)} joint panel outcomes.')

if __name__=="__main__":
    main()
