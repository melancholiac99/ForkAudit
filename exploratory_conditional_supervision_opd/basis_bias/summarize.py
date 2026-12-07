"""Basis-level U statistics. All scalar products retain their signs."""
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/data3/ForkAudit/fork-branched-opd/basis-bias')
SEEDS=list(range(11,89,11))


def bias(g):
    return (g.sum()-g.trace())/(len(g)*(len(g)-1))


def interval(point,loo):
    loo=np.asarray(loo)
    se=math.sqrt((len(loo)-1)*np.mean((loo-loo.mean())**2))
    # Approximate t7 jackknife interval conditional on this batch.
    return dict(estimate=float(point),se=se,interval=[float(point-2.364624*se),float(point+2.364624*se)])


def drop(g,i):
    return np.delete(np.delete(g,i,axis=-2),i,axis=-1)


def describe(g,reference):
    np.testing.assert_allclose(g,g.T,atol=1e-10)
    g=g/reference
    def stats(x):
        b=bias(x);t=x.trace()/len(x)
        return np.array([b,t-b,t,b/t,x.mean()])
    est=stats(g)
    loo=np.array([stats(drop(g,i)) for i in range(8)])
    names=['systematic_relative_mse','basis_variance_over_reference','total_relative_mse','systematic_fraction','naive_mean_relative_mse']
    out={k:interval(v,j) for k,v,j in zip(names,est,loo.T)}
    out['systematic_relative_rms']=math.sqrt(est[0]) if est[0]>=0 else None
    out['individual_relative_rms']=np.sqrt(np.diag(g)).tolist()
    np.testing.assert_allclose(est[4],est[0]+est[1]/len(g),rtol=1e-10)
    return out


def summarize(stage):
    run=ROOT/stage
    raws=[json.loads(t) for t in (run/'raw.jsonl').read_text().splitlines()]
    assert [r['label'] for r in raws]==['A','full:88',*[f'{k}:88' for k in range(20261210,20261218)]]
    p,l=(np.array(raws[1][k]) for k in ('param','logit'))
    sp=np.array([r['param'] for r in raws[2:]])
    full=raws[0]
    previous=json.loads((HERE.parent/'mechanism/aggregation/results.json').read_text())[stage]['signals']
    fit=json.loads((run/'fit.json').read_text())
    out={}
    for key,matrix,ref in [('logit',l,full['logit'][0][0]),('parameter',p,full['param'][0][0]),('feedback',np.array(fit['feedback_gram']),fit['feedback_A'])]:
        out[key]=describe(matrix,ref)
        if key!='feedback':
            old='aggregate' if key=='parameter' else key
            assert abs(ref/previous['A'][old]-1)<.002
            assert abs(matrix[0,0]/previous['C-A'][old]-1)<.025,(stage,key,matrix[0,0],previous['C-A'][old])
    def coherence(pp,ss):
        return bias(pp)/bias(ss.mean(axis=0))
    k=coherence(p,sp)
    byseed=[coherence(drop(p,i),drop(sp,i)) for i in range(8)]
    bysign=[coherence(p,np.delete(sp,i,axis=0)) for i in range(8)]
    out.update(kappa_basis_uncertainty=interval(k,byseed),kappa_sign_uncertainty=interval(k,bysign),
               signed_bias_energy_draws=[bias(s) for s in sp],reference_kappa=previous['A']['kappa'],
               signs=list(range(20261210,20261218)),seeds=SEEDS,raw=raws,fit=fit,
               timing=json.loads((run/'timing.json').read_text()),batch=json.loads((run/'batch.json').read_text()))
    return out


if __name__=='__main__':
    results={s:summarize(s) for s in ('base','A25')}
    (HERE/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
