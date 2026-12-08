"""Fit only on out-of-fold labels. Lock all deployable choices before oracle access."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np

from design import FEATURES,SEED,fit,split

HERE=Path(__file__).resolve().parent
STORE=Path(os.environ.get("PAIR_ALLOCATION_SCRATCH","/dev/shm/opd-pair-allocation-v1"))

def dump(path,payload):
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def data_split():
    prompts=json.loads((HERE.parent/"c_training_sources/inputs.json").read_text())["prompts"]
    return split([{"prompt":prompts[str(i)]} for i in range(64)])

def public(q):
    with np.load(STORE/f"public{q}.npz") as f:
        return f["features"],f["keys"],f["decision"]

def calibration(q,allowed):
    assert q in allowed
    x,k,positions=public(q)
    with np.load(STORE/f"single{q}.npz") as f:
        idx,y=f["idx"],f["y"]
    return [(x[idx[k[idx,0]==s]],y[k[idx,0]==s]) for s in positions]

def main():
    donors,folds=data_split()
    choices={}; coefficients=[]
    for test_fold,test in enumerate(folds):
        train=folds[1-test_fold]
        assert set(donors).isdisjoint(test+train) and set(test).isdisjoint(train)
        groups=[g for q in train for g in calibration(q,train)]
        beta={arm:fit(groups,n) for arm,n in FEATURES.items()}
        coefficients.append({arm:b.tolist() for arm,b in beta.items()})
        for q in test:
            x,k,pos=public(q)
            rng=np.random.default_rng(91208+q)
            picks={arm:[] for arm in ("Random",*FEATURES)}
            for s in pos:
                ix=np.flatnonzero(k[:,0]==s)
                picks["Random"].append(int(rng.choice(ix)))
                for arm,n in FEATURES.items():
                    picks[arm].append(int(ix[np.argmax(x[ix,:n]@beta[arm])]))
            choices[q]=picks
    payload=dict(seed=SEED,donors=donors,folds=folds,choices=choices,
                 coefficients_by_test_fold=coefficients)
    lock=HERE/"deployable_choices.json"
    dump(lock,payload)
    payload["deployable_file_sha256"]=hashlib.sha256(lock.read_bytes()).hexdigest()
    for q in choices:
        _,k,pos=public(q)
        with np.load(STORE/f"single{q}.npz") as f:
            ix,y=f["idx"],f["y"]
        picks=[]
        for s in pos:
            which=np.flatnonzero(k[ix,0]==s)
            picks.append(int(ix[which[y[which].argmax()]]))
        choices[q]["Oracle"]=picks
    dump(HERE/"locked_choices.json",payload)

if __name__=="__main__":
    main()
