"""Grade frozen-prefix continuations and compare both budgets on identical questions."""
import argparse
import gzip
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from generate import ARMS, CAP, OUT, SHORT, previous
from common import HERE, ROOT, STUDENT, data, design, save
from grade import graders

FOLDER = Path(__file__).resolve().parent
PARENT_COMMIT = '0e3ca1aeb1d5ddca1e1bbcbf23ece58c8cf52989'
COMPARISONS = [('BPM','Base'), ('Mass','Base'), ('Strict','Base'), ('Mass','BPM')]


def grade_arm(arm, old_only=False):
    assert importlib.metadata.version('math-verify') == '0.8.0'
    tok = AutoTokenizer.from_pretrained(STUDENT, local_files_only=True)
    extract, correct = graders()
    _, gold = data()
    src = previous(arm)
    old = design.read(src)
    raw_hash = hashlib.sha256(src.read_bytes()).hexdigest()
    grades = design.read(ROOT / arm / 'graded.json')
    rows = []
    digests = set()
    suffixes = OUT / arm
    for i, (ref, raw, short) in enumerate(zip(gold, old['rows'], grades, strict=True)):
        assert ref['unique_id'] == raw['id'] == short['id']
        assert raw['length'] == short['length'] == len(raw['ids']) and raw['reason'] == short['reason']
        def score(ids):
            answer = extract(tok.decode(ids, skip_special_tokens=True))
            return dict(answer=answer, correct=bool(correct(answer, ref['answer'])), missing=not bool(answer))
        check = score(raw['ids'])
        assert all(short[k] == v for k,v in check.items()), (arm, raw['id'], short, check)
        long = short.copy()
        if raw['reason'] == 'length' and not old_only:
            assert short['length'] == SHORT
            ext = design.read(suffixes / f'{i:03d}.json')
            assert ext['source_sha256'] == raw_hash and ext['id'] == raw['id'] and ext['cap'] == CAP
            assert 0 < len(ext['suffix']) <= CAP-SHORT and ext['reason'] in ('stop','length')
            assert ext['reason'] != 'length' or len(ext['suffix']) == CAP-SHORT
            if arm != 'Base':
                assert old['key'] == f"{arm}-eval-{ext['policy'][:16]}"
            else:
                assert ext['policy'] == 'Base'
            digests.add(ext['policy'])
            combined = raw['ids'] + ext['suffix']
            long.update(score(combined), length=len(combined), reason=ext['reason'])
        rows.append(dict(id=short['id'], short={k:v for k,v in short.items() if k != 'id'},
                         long={k:v for k,v in long.items() if k != 'id'}))
    if not old_only:
        assert len(digests) == 1 and len(list(suffixes.glob('*.json'))) == ARMS[arm]
        save(OUT / f'{arm}.graded.json', dict(rows=rows, source_sha256=raw_hash, policy=digests.pop()))
    print(arm, 'short reproduced', sum(r['short']['correct'] for r in rows), flush=True)


def paired(a, b, indices):
    d = np.subtract(a, b, dtype=np.int64)
    ci = np.quantile(d[indices].mean(axis=1), [.025, .975])
    return dict(difference=float(d.mean()), ci=ci.tolist(), wins=int((d>0).sum()), losses=int((d<0).sum()))


def summarize():
    arms = {arm:design.read(OUT / f'{arm}.graded.json') for arm in ARMS}
    ids = [r['id'] for r in arms['Base']['rows']]
    assert len(set(ids)) == len(ids) == 468
    indices = np.random.default_rng(42).integers(0, len(ids), (10000,len(ids)))
    scores = {}; stats = {}; hashes = {}
    for arm, obj in arms.items():
        rows = obj['rows']
        assert [r['id'] for r in rows] == ids
        hashes[arm] = dict(original_evaluation=obj['source_sha256'], policy=obj['policy'])
        if arm != 'Base':
            hashes[arm]['xor_sha256'] = design.read(ROOT / arm / 'weights.json')['sha256']
        scores[arm] = {}
        stats[arm] = {}
        for budget in ('short','long'):
            v = [r[budget] for r in rows]
            scores[arm][budget] = np.array([int(r['correct']) for r in v])
            stats[arm][budget] = dict(correct=int(scores[arm][budget].sum()), missing=sum(r['missing'] for r in v),
                                      average_length=float(np.mean([r['length'] for r in v])),
                                      capped=sum(r['reason']=='length' for r in v))
        stats[arm]['long_minus_short'] = paired(scores[arm]['long'], scores[arm]['short'], indices)
    contrasts = {}
    for a,b in COMPARISONS:
        contrasts[f'{a}-{b}'] = {k:paired(scores[a][k],scores[b][k],indices) for k in ('short','long')}
    original = design.read(HERE / 'results.json')
    for pair in contrasts:
        assert contrasts[pair]['short'] == original['contrasts'][pair]
    with (FOLDER/'questions.jsonl.gz').open('wb') as stream:
        with gzip.GzipFile(fileobj=stream, mode='wb', mtime=0) as gz:
            for i, qid in enumerate(ids):
                row = dict(id=qid, results={arm: {k:arms[arm]['rows'][i][k] for k in ('short','long')} for arm in ARMS})
                gz.write((json.dumps(row, ensure_ascii=False)+'\n').encode())
    save(FOLDER/'results.json', dict(original_commit=PARENT_COMMIT, n=len(ids), caps=[SHORT,CAP],
         stats=stats, contrasts=contrasts, hashes=hashes, grader_version=importlib.metadata.version('math-verify'),
         question_results_sha256=hashlib.sha256((FOLDER/'questions.jsonl.gz').read_bytes()).hexdigest()))
    print(json.dumps(dict(stats=stats, contrasts=contrasts), ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=[*ARMS,'summary'])
    parser.add_argument('--old-only', action='store_true')
    args = parser.parse_args()
    if args.arm == 'summary':
        summarize()
    else:
        grade_arm(args.arm, args.old_only)
