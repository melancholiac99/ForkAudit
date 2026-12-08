"""Recompute published panel statistics from the compact per-position evidence."""
import gzip
import json
import math
from collections import Counter

import numpy as np

from design import HERE, read


def check():
    inventory, res, upd = [read(HERE/name) for name in ('inventory.json','results.json','updates.json')]
    with gzip.open(HERE/'positions.jsonl.gz','rt') as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == inventory['sites'] == 768
    keys = [(r['id'],r['student_index']) for r in rows]
    assert len(set(keys)) == len(rows)
    counts = Counter(r['id'] for r in rows)
    assert len(counts)==32 and set(counts.values())=={24}
    for key,stats in res['summary'].items():
        a=np.array([r[key] for r in rows])
        for k,v in [('mean',a.mean()),('median',np.median(a)),('p90',np.quantile(a,.9)),('max',max(a))]:
            assert math.isclose(stats[k],v,rel_tol=1e-12,abs_tol=1e-15)
    x=np.array([[sum(r[k] for r in rows if r['id']==qid) for k in ('dense','removed','dense_g2','removed_g2')] for qid in counts])
    def ratios(x):
        d,e,g,v=x.sum(axis=0)
        return [e/d,math.sqrt(v/g)]
    assert np.allclose(res['ratios'],ratios(x))
    draw=np.random.default_rng(42).integers(0,len(x),(5000,len(x)))
    assert np.allclose(np.quantile([ratios(x[j]) for j in draw],[.025,.975],axis=0).T,res['question_bootstrap_ci'])
    assert sum(r['q_u']>=.01 for r in rows)==res['q_u_above_1pct']
    assert sum(r['q_u']>=.05 for r in rows)==res['q_u_above_5pct']
    assert all(-1e-12<=r['two_bin_removed']<=r['removed']+1e-12<=r['dense']+2e-12 for r in rows)
    assert len(upd['batches'])==3 and upd['parameters']>3_000_000_000
    assert [q for b in upd['batches'] for q in b['questions']]==list(counts)[:6]
    for b in upd['batches']:
        assert b['sites']==8 and b['max_probability_replay_error']<.001
        for k in ('gradient','adamw','adam_no_decay'):
            a=b[k]
            ratio=a['merged_norm']/a['dense_norm']
            assert math.isclose(a['relative_removed']**2,1+ratio**2-2*ratio*a['cosine'],abs_tol=1e-12)
    route=read(HERE/'routes.json')
    rr=route['positions']
    lookup={(r['id'],r['student_index']):r for r in rows}
    assert len(rr)==192 and list(dict.fromkeys(r['id'] for r in rr)) == list(counts)[::4]
    for r in rr:
        assert math.isclose(sum(r[k] for k in ('exact','shorter_to_shared','shorter_to_u')),1.,abs_tol=1e-12)
        assert 0 <= r['shared_tv'] <= r['shorter_to_shared']/(r['exact']+r['shorter_to_shared'])+1e-12
        assert math.isclose(r['shorter_to_u'],lookup[r['id'],r['student_index']]['q_u'],rel_tol=1e-3,abs_tol=1e-8)
    print('Verified 768 positions, question intervals, three update summaries, and 192 route decompositions.')


if __name__ == '__main__':
    check()
