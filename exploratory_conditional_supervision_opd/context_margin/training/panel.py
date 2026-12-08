"""Score fixed pairs from the archived Base panel before or after training."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
HIGH=HERE.parents[1]/'residual_recovery/high_probability_reversals'
ARCHIVE=HIGH/'candidate_scores.npz'
PAIRS=HERE.parent/'pairs.csv'


def audit_split():
    probe=json.loads((ROOT/'exploratory_teacher_shift_recovery/inputs.json').read_text())
    held={probe['prompts'][k]['raw'].strip() for k in probe['groups']['Self']}
    table=pq.read_table('/mnt/data3/ForkAudit/fork-branched-opd/selfrl-opd/train.parquet',columns=['prompt'])
    train={msg['content'].strip() for r in table.to_pylist() for msg in r['prompt'] if msg['role']=='user'}
    assert len(held)==32 and held.isdisjoint(train)
    return len(train)


def forward(arm,model,cache):
    sys.path.insert(0,str(HIGH))
    import forward as hist
    cache.mkdir(parents=True,exist_ok=True)
    hist.CACHE=cache
    if not (cache/'support.npz').exists():
        hist.run('support')
    with np.load(cache/'support.npz') as cap, np.load(ARCHIVE) as ref:
        assert np.array_equal(cap['ids'][ref['state']],ref['ids'])
        assert np.array_equal(cap['meta'][ref['state']],ref['meta'])
    hist.MODELS[arm]=model
    hist.run(arm)


def evaluate(cache=None):
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()==json.loads((HERE.parent/'results.json').read_text())['sha256']
    assert hashlib.sha256(PAIRS.read_bytes()).hexdigest()==json.loads((HERE.parent/'paired_control/results.json').read_text())['input_sha256']
    pairs=np.genfromtxt(PAIRS,delimiter=',',names=True)
    with np.load(ARCHIVE) as data:
        rows=np.searchsorted(data['state'],np.column_stack((pairs['state_s'],pairs['state_t'])))
        ids=data['ids'][rows]; ind=[]
        for col in ('token_i','token_j'):
            hit=ids==pairs[col][:,None,None];assert np.all(hit.sum(-1)==1)
            ind.append(hit.argmax(-1))
        def margins(z):
            return z[rows,ind[0]]-z[rows,ind[1]]
        scores={k:margins(data[k].astype(float)) for k in ('Base','Teacher','A','F','M')}
        if cache:
            for k in ('Mean','Difference'):
                with np.load(cache/f'{k}.npz') as extra:
                    scores[k]=margins(extra['fp32'][data['state']].astype(float))
        prompts=data['meta'][:,0][rows]
    t=scores.pop('Teacher'); assert np.all(t!=0)
    np.testing.assert_allclose(t,np.column_stack((pairs['teacher_s'],pairs['teacher_t'])),atol=1e-10)
    opposite=t.prod(1)<0
    strata={'all':np.ones(len(t),bool),'opposite':opposite,'same':~opposite,
            'opposite_base_same':opposite&(scores['Base'].prod(1)>0)}
    result={k:{s:float(((z[m]*t[m]>0).all(1)).mean()) for s,m in strata.items()} for k,z in scores.items()}
    result['split']={'held':32,'unique_train_texts':audit_split(),'pairs':len(t)}
    if cache:
        gain=((scores['Difference']*t>0).all(1).astype(float)-(scores['Mean']*t>0).all(1))
        keys,idx=np.unique(np.sort(prompts,axis=1),axis=0,return_inverse=True)
        draw=np.random.default_rng(42).multinomial(32,np.full(32,1/32),size=10000)
        W=draw[:,keys[:,0]]*draw[:,keys[:,1]]
        def bootstrap(mask):
            denom=W@np.bincount(idx[mask],minlength=len(keys))
            return (W@np.bincount(idx[mask],gain[mask],minlength=len(keys)))/denom
        it=bootstrap(opposite)-bootstrap(~opposite)
        result['interaction_pp']=[100*(gain[opposite].mean()-gain[~opposite].mean()),*np.quantile(100*it,[.025,.975])]
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--forward',choices=('Mean','Difference'));p.add_argument('--model',type=Path)
    p.add_argument('--cache',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.forward:
        forward(a.forward,a.model,a.cache)
    else:
        out=json.dumps(evaluate(a.cache),indent=2)+'\n'
        if a.output:a.output.write_text(out)
        else: print(out)
