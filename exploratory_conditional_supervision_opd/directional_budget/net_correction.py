"""Two exploratory Base JVP curves on the frozen near-tie panel."""
import json
import numpy as np
from common import HERE, SHARED, S0, LAMBDAS, base_gram, coeff, load_panel, scores

def contrasts(x, ref):
    gain = (ref['linear'] <= 0) & (x['linear'] > 0)
    loss = (ref['linear'] > 0) & (x['linear'] <= 0)
    net = gain.astype(int) - loss
    assert net.sum() == (x['linear'] > 0).sum() - (ref['linear'] > 0).sum()
    return dict(rescued=gain, harmed=loss, net=net, slope=x['linear'],
                quadratic_cost=x['linear']-x['adjusted'], mse_gain=x['adjusted'],
                mse_difference=x['adjusted']-ref['adjusted'])

def main():
    g = base_gram()
    g[:4,:4] = json.loads((SHARED/'geometry.json').read_text())['gram']
    folds = []
    for f in (0,1):
        with np.load(SHARED/f'A{f}.npz') as a, np.load(SHARED/f'F{f}.npz') as axis:
            np.testing.assert_array_equal(a['state'],axis['state'])
            old, teacher, idx, near, dyad = load_panel(a['state'])
            curve = {}
            for l in LAMBDAS:
                weight = S0*coeff(g,f,l)
                dz = weight[f]*a['pairs'].astype(float) + weight[2+f]*axis['pairs'].astype(float)
                s = scores(old,teacher,dz,idx)
                curve[l] = {k:s[k][near] for k in ('adjusted','linear')}
            folds.append({l:contrasts(row,curve[1.]) for l,row in curve.items()})
    dyads, ids = np.unique(np.sort(dyad[near],axis=1),axis=0,return_inverse=True)
    ids = ids.ravel()
    freq = np.random.default_rng(42).multinomial(32,[1/32]*32,size=10000)
    weights = freq[:,dyads[:,0]]*freq[:,dyads[:,1]]
    denom = weights@np.bincount(ids)
    result = {}
    for l in LAMBDAS:
        row = {}
        for k in folds[0][l]:
            v = np.stack([fold[l][k] for fold in folds])
            row[k] = dict(mean=float(v.mean()), folds=v.mean(1).tolist())
            if k in ('rescued','harmed','net'):
                row[k]['counts_by_fold'] = v.sum(1).tolist()
            if k in ('net','mse_difference'):
                draws = (weights@np.bincount(ids,weights=v.mean(0)))/denom
                row[k]['prompt95'] = np.quantile(draws,[.025,.975]).tolist()
        result[str(l)] = row
    (HERE/'net_correction.json').write_text(json.dumps(result,indent=2)+'\n')
    for l,d in result.items():
        print(l,*(round(d[k]['mean'],6) for k in ('slope','quadratic_cost','mse_gain')),
              *(sum(d[k]['counts_by_fold']) for k in ('rescued','harmed','net')),
              d['mse_difference'].get('prompt95'),d['net'].get('prompt95'))

if __name__=='__main__':main()
