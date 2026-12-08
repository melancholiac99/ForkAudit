"""First-order break-even multipliers on the fixed Base near-tie panel."""
import json
import numpy as np

from common import HERE, LAMBDAS, SHARED, S0, load_panel, preference_changes


def summarize(p, q):
    eligible = p <= 0
    finite = eligible & (q > 0)
    threshold = -p[finite] / q[finite]
    return dict(
        nonpositive=int(eligible.sum()), finite=int(finite.sum()),
        no_finite_multiplier=int((eligible & ~finite).sum()),
        conditional_finite_quantiles=dict(zip(('p10', 'p25', 'p50', 'p75', 'p90'),
                                             np.quantile(threshold, [.1, .25, .5, .75, .9]).tolist())),
        rescue_counts={str(l): int((eligible & (p + l*q > 0)).sum()) for l in LAMBDAS})


def main():
    gram = np.asarray(json.loads((SHARED/'geometry.json').read_text())['gram'])
    ps, qs = [], []
    for fold in range(2):
        with np.load(SHARED/f'A{fold}.npz') as a, np.load(SHARED/f'F{fold}.npz') as f:
            np.testing.assert_array_equal(a['state'], f['state'])
            old, teacher, idx, near, prompts = load_panel(a['state'])
            unit = S0 / np.sqrt(gram[fold, fold])
            k = gram[fold, fold+2] / gram[fold+2, fold+2]
            target, dp = preference_changes(old, teacher, unit*k*f['pairs'].astype(float), idx)
            _, da = preference_changes(old, teacher, unit*a['pairs'].astype(float), idx)
            ps.append((2*target*dp).mean(1)[near])
            qs.append((2*target*(da-dp)).mean(1)[near])
    p, q = np.stack(ps), np.stack(qs)
    result = dict(by_fold=[summarize(x,y) for x,y in zip(p,q)], pooled=summarize(p,q))
    dyads, inverse = np.unique(np.sort(prompts[near], axis=1), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    freq = np.random.default_rng(42).multinomial(32, [1/32]*32, size=10000)
    weights = freq[:,dyads[:,0]] * freq[:,dyads[:,1]]
    def resample(mask):
        return weights @ np.bincount(inverse, weights=mask.sum(0), minlength=len(dyads))
    denominator = resample(p<=0)
    assert (denominator>0).all()
    result['rescue_fractions'] = {}
    for l in LAMBDAS:
        mask = (p<=0) & (p+l*q>0)
        draws = resample(mask)/denominator
        result['rescue_fractions'][str(l)] = dict(rate=float(mask.sum()/(p<=0).sum()),
                                                  prompt95=np.quantile(draws,[.025,.975]).tolist())
    previous=json.loads((HERE/'function_overlap.json').read_text())
    np.testing.assert_allclose(result['rescue_fractions']['1.0']['rate'],
                               previous['rescued_given_P_nonpositive']['pooled'])
    (HERE/'correction_multiplier.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
