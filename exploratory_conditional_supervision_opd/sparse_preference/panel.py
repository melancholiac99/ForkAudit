"""Score the locked historical matches and both 1.10:1 endpoints on the same matches."""
import argparse
import csv
import json
import sys

import numpy as np

from runtime_common import HERE, ROOT, save, sha

PANEL = HERE.parent/'residual_recovery/high_probability_reversals'
sys.path.insert(0, str(PANEL.parent/'context_reversals'))
from analyze import estimates, packed, shifts, summands

ARMS = ('Direct-1','Functional-1')


def forward(arm, model):
    sys.path.insert(0, str(PANEL))
    import forward as historical
    # Use the same saved trajectories, dtype, absolute state order and frozen support.
    history = json.loads((PANEL/'results.json').read_text())
    for name, digest in history['sources'].items():
        assert sha(HERE.parents[1]/name) == digest
    folder = ROOT/'panel'
    folder.mkdir(exist_ok=True)
    support = historical.CACHE/'support.npz'
    with np.load(PANEL/'candidate_scores.npz') as archive, np.load(support) as full:
        for k in ('ids','meta'):
            np.testing.assert_array_equal(full[k][archive['state']], archive[k])
    try:
        (folder/'support.npz').symlink_to(support)
    except FileExistsError:
        assert (folder/'support.npz').resolve() == support.resolve()
    historical.CACHE = folder
    historical.MODELS[arm] = model
    historical.run(arm)


def report(reference_only):
    history = json.loads((PANEL/'results.json').read_text())
    names = history['questions']
    file = PANEL/'matches_5pct.csv'
    with file.open() as stream:
        matches = list(csv.DictReader(stream))
    with np.load(PANEL/'candidate_scores.npz') as archive:
        state, ids, meta = (archive[k] for k in ('state','ids','meta'))
        data = {arm:dict(fp32=archive[arm]) for arm in ('Base','Teacher','A','F')}
    if not reference_only:
        for arm in ARMS:
            with np.load(ROOT/'panel'/f'{arm}.npz') as src:
                data[arm] = dict(fp32=src['fp32'][state])
    mapping = {tuple(k):i for i,k in enumerate(meta[:,:3].tolist())}
    rows = {k:[] for k in ('s','i','j','q')}
    for n, row in enumerate(matches):
        assert int(row['match'])==n//2 and row['side']==('plus','minus')[n%2]
        q = names.index(row['qid'])
        s = mapping[q,int(row['archive']),int(row['depth'])]
        i, = np.where(ids[s]==int(row['lo']))[0]
        j, = np.where(ids[s]==int(row['hi']))[0]
        for k,v in zip(rows,(s,i,j,q),strict=True):
            rows[k].append(v)
    rows = {k:np.array(v) for k,v in rows.items()}
    if not reference_only:
        # Minimal reusable student evidence for exactly the selected endpoint states.
        keep = np.unique(rows['s'])
        np.savez_compressed(HERE/'panel_scores.npz',state=state[keep],ids=ids[keep],
                            **{arm:data[arm]['fp32'][keep] for arm in ARMS})
    scores = shifts(data,rows,'fp32')
    for name in ('Base','Teacher'):
        np.testing.assert_allclose(scores[name][0],[float(r[name.lower()+'_gap']) for r in matches])
    p,n = np.arange(0,len(matches),2),np.arange(1,len(matches),2)
    assert len(p)==3748
    counts = np.random.default_rng(20261124).integers(0,32,(10000,32))
    counts = np.stack([(counts==i).sum(1) for i in range(32)],axis=1)
    result = {}
    close = abs(scores['Base'][0])<=np.log(1.10)
    for tier, keep in [('all',np.ones(len(p),bool)),('near_tie',close[p]&close[n])]:
        pos, neg = p[keep], n[keep]
        dyads, group = np.unique(np.sort(np.column_stack([rows['q'][pos],rows['q'][neg]]),axis=1),
                                 axis=0,return_inverse=True)
        weights = np.vstack([np.ones(len(dyads)),counts[:,dyads[:,0]]*counts[:,dyads[:,1]]])
        arms = {}
        for arm, vals in summands(scores,pos,neg).items():
            vals['count'] = np.ones(len(pos))
            sums = {k:np.bincount(group,weights=v) for k,v in vals.items()}
            arms[arm] = estimates(sums,weights)
            for label in ('raw','adjusted'):
                arms[arm][label+'_mse_reduction'] = (weights@sums[label+'_saved'])/(weights@sums['count'])
        if tier=='all':
            for arm in ('A','F'):
                for k in ('strict','raw_recovery','adjusted_recovery'):
                    target = history['tiers']['0.05']['arms'][arm]['metrics'][k]['value']
                    np.testing.assert_allclose(arms[arm][k][0],target)
        if not reference_only:
            for left,right in (('Functional-1','Direct-1'),('F','A'),('Direct-1','A'),('Functional-1','F')):
                arms[f'{left}_minus_{right}'] = {k:v-arms[right][k] for k,v in arms[left].items()}
            arms['sparse_minus_dense_difference'] = {k:v-arms['F_minus_A'][k]
                for k,v in arms['Functional-1_minus_Direct-1'].items()}
        result[tier] = dict(matches=len(pos),dyads=len(dyads),
             arms={a:{k:packed(v) for k,v in metrics.items()} for a,metrics in arms.items()})
    save(HERE/('panel_reference.json' if reference_only else 'panel_results.json'),
         dict(match_sha256=sha(file), scores_sha256=sha(PANEL/'candidate_scores.npz'),tiers=result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference-only',action='store_true')
    parser.add_argument('--forward',choices=ARMS)
    parser.add_argument('--model')
    args = parser.parse_args()
    if args.forward:
        forward(args.forward,args.model)
    else:
        report(args.reference_only)
