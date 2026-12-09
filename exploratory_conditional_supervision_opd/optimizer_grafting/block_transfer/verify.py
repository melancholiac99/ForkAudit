"""Replay preregistered splits, selection, held projections and paired intervals."""
import hashlib
import json
from pathlib import Path

import numpy as np

from selection import fit, value


def read(path):
    return json.loads((Path(__file__).resolve().parent / path).read_text())


def verify():
    ids = read('../fusion/panel.json')['questions']
    order = sorted(ids, key=lambda i: hashlib.sha256(('block-transfer-v1:' + i).encode()).digest())
    for step in (1, 25):
        answers = read(f'current{step}.json')
        assert len(set(ids)) == 32 and set(answers) == set(ids)
        assert all(0 < len(x) <= 64 for x in answers.values())
        history = read(f'../fusion/step{step}.json')['arms']['0.0']['finite']
        for kind in ('current', 'fixed'):
            record = read(f'step{step}-{kind}.json')
            differences = []
            for i, fold in enumerate(record['folds']):
                source, target = order[:16], order[16:]
                if i:
                    source, target = target, source
                assert (source, target) == (fold['source'], fold['target'])
                local, shared, ceilings = fit(fold['stats'])
                np.testing.assert_allclose(local, fold['block_alpha'])
                assert shared == fold['shared_alpha'] and ceilings == fold['ceilings']
                assert len(set(record['blocks'])) == len(local) == len(record['blocks'])
                mat = np.array(record['folds'][1-i]['stats'])
                for arm, alpha in [('graft', 0), ('global', shared), ('block', local)]:
                    slope = value(mat[:,0], mat[:,1], mat[:,2].clip(0,1), alpha).sum()
                    np.testing.assert_allclose(slope, fold['held_slopes'][arm])
                    assert fold['arms'][arm]['max_mix_norm_error'] < 1e-5
                if kind == 'fixed':
                    np.testing.assert_allclose(fold['arms']['graft']['finite'],
                                               [history[ids.index(q)] for q in target], rtol=.001, atol=.00002)
                differences.append(np.subtract(fold['arms']['block']['finite'], fold['arms']['global']['finite']))
            rng = np.random.default_rng(42)
            draws = sum(rng.choice(x, (10000,16)).sum(1) for x in differences) / 32
            score = read('results.json')[f'{step}-{kind}']
            np.testing.assert_allclose(np.percentile(draws, [2.5,97.5]), score['interval'])
            np.testing.assert_allclose(np.mean(differences, axis=1), score['folds'])
            print(step, kind, len(local), record['device'], np.mean(differences)/score['means']['global'])


if __name__ == '__main__':
    verify()
