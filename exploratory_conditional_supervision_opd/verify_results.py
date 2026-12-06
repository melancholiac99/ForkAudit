"""Reproduce paired inference from archived answers and verify step-level reductions."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DISK = Path('/mnt/data3/ForkAudit/fork-branched-opd')


def verify():
    results = json.loads((HERE/'results.json').read_text())
    questions = json.loads((HERE/'per_question.json').read_text())
    lookup = {(r['task'],r['model'],r['question']):r for r in questions}
    assert len(questions)==len(lookup)==2800
    rng = np.random.default_rng(20261124)
    macro = {}
    counts = {}
    for task,n,k in [('math500',500,2),('aime24',30,12),('aime25',30,12)]:
        draw = rng.integers(n,size=(10000,n))
        estimates = {}
        for model in ('B0','A','B','C','D'):
            disk = DISK/('short-prefix-opd' if model in ('B0','A') else 'conditional-supervision')
            state = 'short50' if model=='A' else model
            scores = np.full((n,k),np.nan)
            tokens = np.zeros(n,dtype=int)
            for lane in range(4):
                path=disk/'evaluation'/state/task/f'{lane}.jsonl.gz'
                receipt=json.loads(path.with_suffix('.receipt.json').read_text())
                assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt['sha256']
                with gzip.open(path,'rt') as f:
                    for line in f:
                        row=json.loads(line)
                        i,j=row['question'],row['sample']
                        assert i%4==lane and np.isnan(scores[i,j]) and len(row['ids'])==row['length']
                        scores[i,j]=row['correct']
                        tokens[i]+=row['length']
                assert receipt['rows']==len(range(lane,n,4))*k
            for i in range(n):
                r=lookup[task,model,i]
                assert (r['n'],r['correct'],r['tokens'])==(k,scores[i].sum(),tokens[i])
            counts[f'{model}/{task}']=int(scores.sum())
            estimates[model]=scores.mean(1)
            np.testing.assert_allclose(scores.mean(),results[task]['models'][model]['accuracy'])
        for pair,rec in results[task]['paired'].items():
            arm,ref=pair.split('-')
            dif=100*(estimates[arm]-estimates[ref])
            boot=dif[draw].mean(1)
            np.testing.assert_allclose(rec['ci'],np.percentile(boot,[2.5,97.5]),atol=1e-10)
            np.testing.assert_allclose(rec['pp'],dif.mean(),atol=1e-10)
            if task!='math500':
                macro.setdefault(pair,[]).append(boot)
    for pair,boots in macro.items():
        np.testing.assert_allclose(results['two_aime_macro'][pair]['ci'],np.percentile(np.mean(boots,axis=0),[2.5,97.5]),atol=1e-10)
        np.testing.assert_allclose(results['two_aime_macro'][pair]['pp'],np.mean([results[t]['paired'][pair]['pp'] for t in ('aime24','aime25')]))
    for task,arms in results['retained_gain'].items():
        pairs=results[task] if task=='two_aime_macro' else results[task]['paired']
        for arm,ratio in arms.items():
            np.testing.assert_allclose(ratio,pairs[arm+'-B0']['pp']/pairs['A-B0']['pp'])
    for arm in 'BCD':
        def rows(file):
            return list(map(json.loads,(HERE/'logs'/arm/'formal'/file).read_text().splitlines()))
        signals=rows('feedback.jsonl')
        steps=rows('training_log.jsonl')
        assert [x['step'] for x in signals]==[x['step'] for x in steps]==list(range(1,51))
        assert all(s['states']==r['data']['selfrl/response_tokens'] and r['data']['selfrl/parameter_move_l2']>0 for s,r in zip(signals,steps))
        np.testing.assert_allclose(results['training'][arm]['recovery'],1-sum(s['fit_kl']*s['states'] for s in signals)/sum(s['base_kl']*s['states'] for s in signals))
        np.testing.assert_allclose(results['training'][arm]['mean_step_relative_weighted_rmse'],np.mean([s['relative_weighted_rmse'] for s in signals]))
    print('Verified 60 shards, 8600 responses, 2800 question aggregates, 150 training steps and paired summaries.',counts)


if __name__=='__main__':
    verify()
