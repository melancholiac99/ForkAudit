"""Frozen endpoint comparison, conditioned only on initial free-logit instructions."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT.parents[1]/'functional_only'))
from functional import components
sys.path.insert(0, str(PARENT.parent/'context_reversals'))
from analyze import estimates, packed, shifts, summands

ARMS = ('A','F','M')
METRICS = ('strict','opposite','net','final','raw_recovery','adjusted_recovery')
LEVELS = (0, .10, .25, .50, .75, .90, 1)


def normalizers(archive):
    path = HERE/'teacher_normalizers.npz'
    if not path.exists():
        with np.load('/dev/shm/opd-high-probability-reversals/Teacher.npz') as original:
            idx = archive['state']
            np.testing.assert_array_equal(original['fp32'][idx], archive['Teacher'])
            np.savez_compressed(path,state=idx,logZ=original['logZ'][idx])
    with np.load(path) as f:
        np.testing.assert_array_equal(f['state'],archive['state'])
        return f['logZ'].astype(float)


def local(lp,lq):
    w = lp.softmax(1)
    original = w*(lq-lp)
    mass,entropy,_ = components(lp,original)
    advantages = {'A':original,'F':mass+entropy}
    gradients = {}
    tail = 1-lp.exp().sum(1)
    # OTHER collects the tail exactly for the sixteen head derivatives.
    sample = torch.nonzero(tail>1e-5).flatten()[:64]
    assert len(sample)==64
    errors = {}
    for arm,a in advantages.items():
        grad = a-lp.exp()*a.sum(1,keepdim=True)
        logits = torch.cat((lp[sample],tail[sample,None].log()),dim=1).detach().requires_grad_()
        logprob = logits.log_softmax(1)[:,:16]
        ratio = (logprob-logprob.detach()).exp()
        auto, = torch.autograd.grad((ratio*a[sample]).sum(),logits)
        errors[arm] = float((auto[:,:16]-grad[sample]).abs().max())
        assert errors[arm] < 1e-12
        gradients[arm] = grad.numpy()
    return gradients, errors


def summarize(mask, values, q, identities, sample_counts):
    count = int(mask.sum())
    if not count:
        return {'n':0}
    pairs, group = np.unique(np.sort(q[mask],axis=1),axis=0,return_inverse=True)
    keys, iid, freq = np.unique(identities[mask],axis=0,return_inverse=True,return_counts=True)
    weights = np.vstack([np.ones(len(pairs)),sample_counts[:,pairs[:,0]]*sample_counts[:,pairs[:,1]]])
    out = dict(n=count, identities=len(keys), questions=len(np.unique(q[mask])), dyads=len(pairs))
    draws = {}
    out['arms'] = {}
    for arm in ARMS:
        e = {key:v[mask] for key,v in values[arm].items()}
        e['count'] = np.ones(count)
        totals = {key:np.bincount(group,weights=v) for key,v in e.items()}
        d = estimates(totals,weights)
        draws[arm] = d
        bal = estimates(e,1/freq[iid])
        out['arms'][arm] = dict(metrics={k:packed(d[k]) for k in METRICS},
                                identity_balanced={k:float(bal[k]) for k in METRICS},
                                both_correct=int(e['strict'].sum()),both_reverse=int(e['opposite'].sum()))
    out['differences'] = {f'F-{other}':{k:packed(draws['F'][k]-draws[other][k]) for k in METRICS}
                          for other in ('A','M')}
    return out


def run():
    torch.set_num_threads(1)
    sources = [PARENT/'candidate_scores.npz',PARENT/'matches_5pct.csv',PARENT/'results.json']
    archive = np.load(sources[0])
    parent = json.loads(sources[2].read_text())
    names = parent['questions']
    meta,ids = archive['meta'],archive['ids']
    with sources[1].open() as f:
        events = list(csv.DictReader(f))
    lookup = {tuple(row[:3]):i for i,row in enumerate(meta)}
    state = np.array([lookup[(names.index(r['qid']),int(r['archive']),int(r['depth']))] for r in events])
    pos = {}
    for label in ('lo','hi'):
        tok = np.array([int(r[label]) for r in events])
        hit = ids[state]==tok[:,None]
        assert (hit.sum(1)==1).all()
        pos[label] = np.argmax(hit,axis=1)
    left,right = pos['lo'],pos['hi']
    rows = dict(s=state,i=left,j=right)
    data = {arm:{'fp32':archive[arm]} for arm in ('Base','Teacher',*ARMS)}
    scores = shifts(data,rows,'fp32')
    y = np.sign(scores['Teacher'][1])
    plus,minus = np.arange(0,len(events),2),np.arange(1,len(events),2)
    assert (y[plus]==1).all() and (y[minus]==-1).all()
    assert all(events[i]['match']==events[i+1]['match']==str(j) for j,i in enumerate(plus))
    for a in ARMS:
        np.testing.assert_allclose(scores[a][1],[float(r[a+'_shift']) for r in events],atol=1e-12)
    def logp(key,logz):
        return torch.from_numpy(archive[key].astype(float)-logz[:,None])
    grad,checks = local(logp('Base',archive['base_logZ']),logp('Teacher',normalizers(archive)))
    u = {a:(y*(g[state,left]-g[state,right])).reshape(-1,2) for a,g in grad.items()}
    ref,func = u['A'],u['F']
    eligible = (ref>0).all(1)
    supported = (func>0).sum(1)
    strata = {str(k):eligible&(supported==k) for k in (0,1,2)}
    assert [int(s.sum()) for s in strata.values()]==[748,1850,1122]
    clear = eligible&((func < -1e-6)&(-func>=.10*ref)).all(1)
    assert not (clear & ~strata['0']).any()
    values = summands(scores,plus,minus)
    q = meta[state,0].reshape(-1,2)
    pairs = np.column_stack((ids[state[plus],left[plus]],ids[state[plus],right[plus]]))
    random = np.random.default_rng(20261124).integers(0,len(names),(10000,len(names)))
    counts = np.stack([(random==i).sum(1) for i in range(len(names))],axis=1)
    out = dict(autograd_max_abs_error=checks,excluded=int((~eligible).sum()),quantile_levels=LEVELS,strata={})
    for label,mask in {**strata,'clearly_opposed':clear,'parent_all':np.ones(len(eligible),dtype=bool)}.items():
        result = summarize(mask,values,q,pairs,counts)
        if mask.any():
            f,a = func[mask],ref[mask]
            result['magnitude'] = dict(exact_zero=int((f==0).sum()),abs_le_1e6neg=int((abs(f)<=1e-6).sum()),
                near_zero_either_match=int((abs(f)<=1e-6).any(1).sum()),endpoints=f.size,
                u_F=np.quantile(f,LEVELS).tolist(),u_A=np.quantile(a,LEVELS).tolist(),
                F_over_A=np.quantile(f[a>0]/a[a>0],LEVELS).tolist())
        out['strata'][label] = result
    for arm in ARMS:
        for metric in METRICS:
            old=parent['tiers']['0.05']['arms'][arm]['metrics'][metric]
            current=out['strata']['parent_all']['arms'][arm]['metrics'][metric]
            for k in ('value','ci95'):
                np.testing.assert_allclose(current[k],old[k],atol=1e-12)
    with (HERE/'per_match.csv').open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['parent_match','plus_qid','minus_qid','lo','hi','A_both_support','F_n_support','clear_opposition',
                         'signed_uA_plus','signed_uA_minus','signed_uF_plus','signed_uF_minus',
                         *[arm+'_'+m for arm in ARMS for m in ('strict','opposite','final')]])
        for j in range(len(q)):
            writer.writerow([j,*[names[i] for i in q[j]],*pairs[j],int(eligible[j]),supported[j],int(clear[j]),
                             *ref[j],*func[j],*[int(values[arm][m][j]) for arm in ARMS for m in ('strict','opposite','final')]])
    out['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [*sources,HERE/'teacher_normalizers.npz']}
    (HERE/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run()
