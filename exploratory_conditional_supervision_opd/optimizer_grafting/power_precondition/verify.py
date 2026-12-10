"""Audit archived panel results and recompute directional cosines in float64 on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ARMS = ('adam', 'graft', 'fusion', '0.05', '0.1', '0.25', '0.5')


def read(path):
    return json.loads(path.read_text())


def audit_cosines(folder, meta, step):
    # For a block, d(alpha) is proportional to m * inverse_denominator**alpha.
    # The scale of each block in the full-vector cosine is its squared Adam radius.
    numerator = np.zeros(len(ARMS))
    energy = 0.
    files = sorted(folder.glob('mom-*.bin'))
    assert len(files) == 339
    for path in files:
        m = np.memmap(path, mode='r', dtype='float32')
        v = np.memmap(path.with_name('var-' + path.name[4:]), mode='r', dtype='float32')
        assert m.shape == v.shape
        terms = np.zeros((5, 2))
        mass = 0.
        for i in range(0, m.size, 1 << 20):
            section = slice(i, i + (1 << 20))
            w = np.square(m[section], dtype='float64')
            inv = 1 / (np.sqrt(v[section].astype('float64') / (1-meta['betas'][1]**step)) + meta['eps'])
            mass += w.sum()
            for j, alpha in enumerate((1., .05, .1, .25, .5)):
                factor = inv if alpha == 1. else inv**alpha
                terms[j, 0] += np.einsum('i,i->', w, factor)
                terms[j, 1] += np.einsum('i,i,i->', w, factor, factor)
        if not mass:
            continue
        cos = terms[:, 0] / np.sqrt(mass * terms[:, 1])
        c = cos[0]
        fusion = (.75 + .25*c) / np.sqrt(.75**2 + .25**2 + .375*c)
        weight = terms[0, 1]  # Common lr and first-moment bias correction cancel.
        numerator += weight * np.array([c, 1., fusion, *cos[1:]])
        energy += weight
    return dict(zip(ARMS, numerator / energy))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, default=Path('/mnt/data5/ForkAudit/block-transfer'))
    parser.add_argument('--snapshots', type=Path, default=Path('/mnt/data4/ForkAudit/graft-A/formal/snapshots'))
    args = parser.parse_args()
    panel = read(HERE.parent/'fusion/panel.json')
    result = {}
    draws = np.random.default_rng(42).integers(32, size=(10000, 32))
    bf = HERE.parent/'bf16_visibility'
    for step in (1, 25):
        path = HERE/f'step{step}.json'
        d = read(path)
        ids = d['qids']
        assert ids == panel['questions'] and len(set(ids)) == len(ids) == 32 and step == d['step']
        means = {}
        fusion = read(HERE.parent/f'fusion/step{step}.json')['arms']
        first = read(bf/'forward.json')[str(step)]
        rest = read(bf/('base_holdout.json' if step == 1 else 'mid_holdout.json'))
        ordered = first['qids'] + rest['qids']
        assert len(ordered) == 32 and set(ordered) == set(ids)
        ix = [ordered.index(q) for q in ids]
        raw = {k: np.asarray(a) for k, a in d['per_question'].items()}
        for method, key in [('adam', '1.0'), ('graft', '0.0')]:
            np.testing.assert_array_equal(raw['fp32_'+method], fusion[key]['finite'])
            field = 'bf16_'+method
            gain = np.subtract(first['scores'][field], first['scores']['bf16_old'])
            np.testing.assert_array_equal(raw[field], np.r_[gain, rest[field]][ix])
        for prec in ('fp32', 'bf16'):
            for arm in ARMS:
                k = f'{prec}_{arm}'
                assert raw[k].shape == (32,) and np.all(np.isfinite(raw[k]))
                means[k] = float(raw[k].mean())
                np.testing.assert_allclose(means[k], d['means'][k], atol=1e-14, rtol=0)
            for arm in ARMS[3:]:
                for base in ('graft', 'fusion'):
                    diff = raw[f'{prec}_{arm}'] - raw[f'{prec}_{base}']
                    ci = np.quantile(diff[draws].mean(axis=1), [.025, .975])
                    np.testing.assert_allclose([diff.mean(), *ci], d['paired'][f'{prec}_{arm[1:]}-{base}'], atol=1e-14, rtol=0)
        error = np.max(np.abs(raw['fp32_fusion'] - fusion['0.25']['finite']))
        assert error == d['max_fusion_archive_error'] < 3e-5 and d['max_radius_error'] < 1e-5
        meta = read(args.snapshots/str(step)/'0.json')
        cos = audit_cosines(args.cache/str(step), meta, step)
        np.testing.assert_allclose(list(cos.values()), [d['cosine'][a] for a in ARMS], atol=2e-6, rtol=0)
        result[str(step)] = dict(result_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                 panel_source_sha256=panel['source_sha256'], fp64_cosines=cos,
                                 max_cosine_error=max(abs(v-d['cosine'][k]) for k,v in cos.items()),
                                 max_fusion_archive_error=error, max_radius_error=d['max_radius_error'],
                                 checked_means=14, checked_paired_intervals=16, logical_tensors=339)
        print(f'Passed step {step}', flush=True)
    (HERE/'verification.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
