"""Check deliverable statistics, trajectory sources and published code digests."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import numpy as np

FOLDER = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    run = Path(os.environ['BPM_MASS_ROOT'])
    res = read(FOLDER/'results.json')
    datafile = FOLDER/'questions.jsonl.gz'
    assert res['questions_sha256'] == sha(datafile)
    with gzip.open(datafile,'rt') as f:
        questions = [json.loads(row) for row in f]
    assert len({q['id'] for q in questions}) == len(questions) == res['n'] == 468
    draws = np.random.default_rng(42).integers(0,468,(10000,468))
    for arm in ('Base','BPM','Mass'):
        source = run/'engine/Base-eval.out.json' if arm=='Base' else run/arm/'evaluation.json'
        assert sha(source) == res['source_sha256'][arm]
        assert [r['id'] for r in read(source)['rows']] == [q['id'] for q in questions]
        if arm != 'Base':
            assert sha(run/arm/'weights.xor') == res['runs'][arm]['archive_sha256']
            for i, step in enumerate(res['runs'][arm]['steps'],1):
                batch = read(run/'engine'/(step['rollout_key']+'.out.json'))
                assert len(batch['rows']) == 64 and step['step'] == i
                assert sum(t['length'] for t in batch['rows']) == step['generated_tokens']
                assert step['beta'] == 0 and step['arm'] == arm
            assert i == 50
        for budget in ('2048','8192'):
            rows = [q['results'][arm][budget] for q in questions]
            s = res['summary'][arm][budget]
            assert sum(r['correct'] for r in rows) == s['correct']
            assert sum(r['reason']=='length' for r in rows) == s['capped']
            assert sum(r['missing'] for r in rows) == s['missing']
            assert sum(r['tail_repeat'] for r in rows) == s['tail_repeat']
            assert sum(r['length'] for r in rows)/len(rows) == s['mean_length']
    for pair,budgets in res['contrasts'].items():
        a,b = pair.split('-')
        for budget,val in budgets.items():
            diff = np.array([int(q['results'][a][budget]['correct'])-
                             int(q['results'][b][budget]['correct']) for q in questions])
            assert val['wins'] == int((diff>0).sum()) and val['losses'] == int((diff<0).sum())
            assert val['difference'] == diff.mean()
            np.testing.assert_array_equal(val['ci'],np.percentile(diff[draws].sum(1)/len(diff),[2.5,97.5]))
    for path,digest in read(FOLDER/'provenance.json')['source_sha256'].items():
        assert sha(FOLDER.parents[2]/path) == digest, path
    print('Verified question-level results, paired intervals, sources and both final policy archives.')


if __name__ == '__main__':
    main()
