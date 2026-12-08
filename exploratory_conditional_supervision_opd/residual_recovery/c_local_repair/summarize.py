"""Paired outcomes and prompt-cluster intervals; probabilities are in percentage points."""
import hashlib
import json
from pathlib import Path

import numpy as np

from run import COLUMNS, HERE, SCRATCH, SOURCE
from data import save

ARMS = COLUMNS[7:]
DRAWS = np.random.default_rng(20261208).multinomial(64, np.full(64, 1/64), 10000)

def estimate(values, q, state, extra=False):
    counts = np.bincount(q, minlength=64)
    totals = np.bincount(q, weights=values, minlength=64)
    rep = (DRAWS * totals).sum(1) / (DRAWS * counts).sum(1)
    result = dict(mean=float(values.mean()), ci95=np.quantile(rep, [.025,.975]).tolist())
    if extra:
        _, ix, n = np.unique(state, axis=0, return_inverse=True, return_counts=True)
        result.update(state_balanced=float((np.bincount(ix, weights=values)/n).mean()),
                      quantiles=np.quantile(values, [.1,.25,.5,.75,.9]).tolist(),
                      fraction_positive=float((values>0).mean()))
    return result

def sigmoid(x):
    return 1/(1+np.exp(-x))

def analyze(rows):
    x = dict(zip(COLUMNS, rows.T))
    q = x["q"].astype(int)
    state = rows[:,:2]
    def stat(v, extra=False):
        return estimate(v, q, state, extra)
    teacher = sigmoid(x["teacher"])
    gaps = {k:100*abs(sigmoid(x[k])-teacher) for k in ARMS}
    quantities = {
        "benefit_other_positions":gaps["base"]-gaps["missing"],
        "cost_corrupted_vs_missing":gaps["corrupted"]-gaps["missing"],
        "benefit_repaired_vs_missing":gaps["missing"]-gaps["repaired"],
        "benefit_repaired_vs_corrupted":gaps["corrupted"]-gaps["repaired"],
        "benefit_precision_isolated":gaps["isolated_C"]-gaps["isolated_A"],
    }
    quantities["interaction_isolated_minus_context"] = quantities["benefit_precision_isolated"]-quantities["benefit_repaired_vs_corrupted"]
    res = dict(pairs=len(rows),states=len(np.unique(state,axis=0)),prompts=len(np.unique(q)),
               arms={},differences={k:stat(v,True) for k,v in quantities.items()})
    for arm in ARMS:
        dz = x[arm]-x["base"]
        res["arms"][arm] = dict(absolute_probability_gap=stat(gaps[arm]),
             gap_closed=stat(gaps["base"]-gaps[arm]), teacher_margin_change=stat(dz),
             fraction_positive_margin=stat(dz>0))
    return res

def checks(rows):
    target = np.load(SOURCE/"targets.npz")["targets"]
    response = np.load(SOURCE/"responses.npz")
    ix = np.flatnonzero(target[:,4])
    by = {tuple(v[:4]):v for v in rows if v[5]<0}
    assert len(by)==len(ix)==665
    r = np.asarray([by[tuple(t[:4])] for t in target[ix]])
    np.testing.assert_allclose(r[:,4:6],target[ix,5:],atol=2e-7)
    diffs = {}
    for idx, name, ref in [(8,"same_C",response["trajectory"][ix,1]),(10,"self_C",response["self_grid"][:,1])]:
        err = abs((r[:,idx]-r[:,7])-ref)
        diffs[name]=dict(max=float(err.max()),median=float(np.median(err)))
        assert err.max()<.002,(name,err.max())
    return diffs

def main():
    target = np.load(SOURCE/"targets.npz")["targets"]
    expected = np.unique(target[target[:,4]!=0,0]).astype(int)
    paths = [SCRATCH/f"q{q:02d}.npz" for q in expected]
    rows = np.concatenate([np.load(p)["rows"] for p in paths])
    assert np.isfinite(rows).all()
    assert len(np.unique(rows[:,:4],axis=0))==len(rows)
    assert len(expected)==63
    ck = checks(rows)
    masks = dict(reversed=rows[:,5]<0, aligned=rows[:,5]>=0)
    results = {name:analyze(rows[m]) for name,m in masks.items()}
    # Historical sensitivity strata are determined entirely by pre-update local scores.
    confirmed = np.load(SOURCE/"score_check.npz")["same_signs"]
    assert confirmed.shape == (len(target),)
    keys = {tuple(t[:4]) for t in target[confirmed & (target[:,4]!=0)]}
    sensitivity = {"confirmed_fp32":np.asarray([tuple(r[:4]) in keys for r in rows]),
                   "strong_reversal":(-rows[:,5]>1e-6)&(-rows[:,5]>=.1*rows[:,4])}
    results["sensitivity"] = {k:analyze(rows[m]) for k,m in sensitivity.items()}
    results.update(validation=ck,clusters=64,unit="pair probability percentage points unless specified",
          full_positions=129979, bootstrap_seed=20261208,source_commit="b639078ed80042e0bcd0035b22b6d01b4ac3634b",
          worker_receipts=[json.loads((SCRATCH/f"worker{i}.json").read_text()) for i in range(4)],
          inputs_sha256={name:hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()
                         for name in ("targets.npz","responses.npz","score_check.npz","environment.json","inputs.json","engine.py","data.py")})
    np.savez_compressed(HERE/"paired_outcomes.npz",rows=rows,columns=np.asarray(COLUMNS))
    save(HERE/"results.json",results)

if __name__=="__main__":
    main()
