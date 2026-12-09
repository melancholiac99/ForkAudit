"""Cross-fitted, exact output-readout correction on archived finite P forwards."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'directional_budget'))
from common import HERE as ARCHIVE, PANEL, SHARED, load_panel, preference_changes, trial


def fit_scale(target, move, mask):
    x = move[mask]
    den = x @ x
    return max(0., (target[mask] @ x) / den) if den else 0.


def design(old, ids, idx):
    row, left, right = idx
    w = np.exp(old - old.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    z = old - (old * w).sum(1, keepdims=True)
    var = (w * z**2).sum(1)
    # Adjoint of the fixed, weighted temperature projection, for a pair gap.
    coef = -(z[row, left] - z[row, right])[:, None] * (w*z)[row]
    coef /= np.where(var[row] > 0, var[row], 1.)[:, None]
    endpoint = np.arange(len(row))
    coef[endpoint, left] += 1.
    coef[endpoint, right] -= 1.
    vocab, inverse = np.unique(ids[row], return_inverse=True)
    return coef, inverse.reshape(ids[row].shape), len(vocab)


def unit_move(features, inverse, size, signal, fit):
    grad = np.bincount(inverse[fit].ravel(),
                       weights=(features[fit]*signal[fit, None]).ravel(), minlength=size)
    length = np.linalg.norm(grad)
    if length:
        grad /= length
    return grad[inverse]


def one(stage, source, qnames, blocks, isolate_dyads=False):
    folder = ARCHIVE/stage
    b = np.load(folder/'baseline.npz')
    old = b['z'].astype(float)
    _, teacher, ix, near, dyad = load_panel(b['state'])
    row, i, j = [x[near.repeat(2)] for x in ix]
    q = dyad[near].ravel()
    ids = np.load(PANEL/'candidate_scores.npz')['ids'][b['state']]
    coef, inv, size = design(old, ids, (row, i, j))
    gap = lambda z: z[row, i] - z[row, j]
    project = lambda z: np.sum(coef*z[row], axis=1)
    def logits(l, s):
        return np.load(folder/(trial(source, l, s)+'.npz'))['z'].astype(float)
    point = logits(0., 1.)
    e, p = project(teacher-old), project(point-old)
    ref_e, ref_p = preference_changes(old, teacher, point-old, ix)
    np.testing.assert_allclose(e, ref_e[near].ravel(), atol=1e-11)
    np.testing.assert_allclose(p, ref_p[near].ravel(), atol=1e-11)
    assert np.isfinite(point).all() and set(q) == set(range(len(qnames)))
    def score_pair(z):
        return project(z-old), gap(z)
    history = {l: [(0., score_pair(old))] + [(s, score_pair(logits(l,s))) for s in (.5,1.,2.)]
               for l in (1.,1.5)}
    if stage == 'base':
        gram = np.array(json.loads((SHARED/'geometry.json').read_text())['gram'])
        a, f = [np.load(SHARED/f'{label}{source}.npz') for label in 'AF']
        for arr in (a,f):
            np.testing.assert_array_equal(arr['state'], b['state'])
        qz = a['pairs'].astype(float) - (gram[source,source+2]/gram[source+2,source+2])*f['pairs']
    records = {}
    parameters = []
    for k in range(4):
        test, cal = blocks[q] == k, blocks[q] == (k+1)%4
        fit = ~(test | cal)
        assert not (set(q[fit]) & set(q[test])) and len(set(q[cal])) == 8
        if isolate_dyads:
            # Remove mixed-role partners from fit/calibration. Keep test endpoints fixed.
            fit &= fit.reshape(-1,2)[:,::-1].ravel().copy()
            cal &= cal.reshape(-1,2)[:,::-1].ravel().copy()
            assert fit.any() and cal.any()
        moves = {'zero': score_pair(old), 'P': score_pair(point)}
        settings = {}
        for name, z, start, signal in [('residual',point,p,e-p), ('original',point,p,e),
                                       ('undo',point,p,-p), ('direct',old,0.,e)]:
            g = unit_move(coef*z[row], inv, size, signal, fit)
            step_logits = z[row]*g
            move = (coef*step_logits).sum(1)
            n = np.arange(len(q))
            margin = step_logits[n,i]-step_logits[n,j]
            alpha = fit_scale(e-start, move, cal)
            settings[name] = alpha
            moves[name] = start+alpha*move, gap(z)+alpha*margin
            if name == 'original':
                same = settings['residual']
                moves['original_same_length'] = start+same*move, gap(z)+same*margin
            # Verify by independent recomputation in the original 16-logit metric.
            after = z[row]+alpha*step_logits
            duplicate = (coef*(after-old[row])).sum(1)
            np.testing.assert_allclose(duplicate, moves[name][0], atol=1e-10)
        for name, l in [('A',1.),('boost',1.5)]:
            s, pair = min(history[l], key=lambda option: np.mean((e[cal]-option[1][0][cal])**2))
            moves[name] = pair
            settings[name] = s
        if stage == 'base':
            qmove = project(qz)
            alpha = fit_scale(e-p, qmove, cal)
            settings['Q_tangent'] = alpha
            moves['Q_tangent'] = p+alpha*qmove, gap(point)+alpha*gap(qz)
        parameters.append(settings)
        for name, (move, margin) in moves.items():
            out = records.setdefault(name, np.full((len(q),3), np.nan))
            out[test,0] = (2*e*move-move**2)[test]
            out[test,1] = (e*move>0)[test]
            out[test,2] = (gap(teacher)*margin>0)[test]
    assert all(np.isfinite(x).all() for x in records.values())
    return q, records, parameters


def main(isolate_dyads=False):
    names = json.loads((PANEL/'results.json').read_text())['questions']
    order = sorted(range(len(names)), key=lambda j: hashlib.sha256(('20261209:'+names[j]).encode()).digest())
    blocks = np.empty(32, int)
    blocks[order] = np.repeat(np.arange(4),8)
    result = {'blocks':dict(zip(names, blocks.tolist()))}
    archive = {}
    for stage in ('base','A25'):
        fits = [one(stage, f, names, blocks, isolate_dyads) for f in (0,1)]
        q = fits[0][0]
        np.testing.assert_array_equal(q, fits[1][0])
        archive['endpoint_question'] = q
        values = {k:np.stack([item[1][k] for item in fits]) for k in fits[0][1]}
        archive.update({stage+'_'+k:v for k,v in values.items()})
        counts = np.bincount(q,minlength=32)
        weights = np.random.default_rng(42).multinomial(32,np.full(32,1/32),size=10000)
        summary = {}
        for name, v in values.items():
            diff = values['residual'][:,:,0]-v[:,:,0]
            sums = np.bincount(q,weights=diff.mean(0))
            draws = (weights@sums)/(weights@counts)
            summary[name] = dict(mse_gain=v[:,:,0].mean(), correct_direction=v[:,:,1].mean(),
                                 rank_agreement=v[:,:,2].mean(), contrast=diff.mean(),
                                 interval=np.quantile(draws,[.025,.975]).tolist(),
                                 source=diff.mean(1).tolist(), equal_question=np.mean(sums/counts),
                                 test_block=[diff[:,blocks[q]==k].mean() for k in range(4)])
        result[stage] = dict(summary=summary, scales=[x[2] for x in fits])
    prefix = 'isolated_' if isolate_dyads else ''
    (HERE/(prefix+'results.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(HERE/(prefix+'endpoint_results.npz'),**archive)


if __name__ == '__main__':
    main()
    main(isolate_dyads=True)
