"""Independently recompute the headline estimates from the two compact public tables."""
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent


def rows(name):
    with gzip.open(HERE/name,'rt') as f:return [json.loads(line) for line in f]


def main():
    sites=rows('sites.jsonl.gz')
    pairs=rows('reversals.jsonl.gz')
    report=json.loads((HERE/'results.json').read_text())
    assert len(sites)==report['sites'] and len(pairs)==report['selected']
    keys=set()
    for r in sites:
        assert min(r['lp_a'],r['lp_b'])>=math.log(.05) and abs(r['base_cached'])<=math.log(2)
        assert max(len(r['phi_a']),len(r['phi_b']))>=2
        assert r['a']<r['b'] and max(r['rank_a'],r['rank_b'])<=16
    for p in pairs:
        a,b=[sites[p[k]] for k in ('positive','negative')]
        key=(a['a'],a['b']);assert key==(b['a'],b['b']) and key not in keys;keys.add(key)
        assert a['q']!=b['q'] and (a['teacher']-a['base_cached'])>=math.log(1.5)
        assert (b['teacher']-b['base_cached'])<=-math.log(1.5)
    for batch in report['batches']:
        for arm in ('Strict','Mismatch','Combined'):
            key='B'+str(batch['index'])+'_'+arm
            gg=[[abs(r['teacher']-r['base'])-abs(r['teacher']-r[key]) for r in
                (sites[p['positive']],sites[p['negative']])] for p in pairs]
            m=batch['arms'][arm]['main']
            assert sum(min(g)>0 for g in gg)==m['both_n'] and sum(max(g)<0 for g in gg)==m['away_n']
            assert abs(statistics.mean(map(statistics.mean,gg))-m['gain']['mean'])<2e-6
    print('confirmed',len(sites),'candidate sites,',len(keys),'opposite-residual identities and nine update readouts')


if __name__=='__main__':
    main()
