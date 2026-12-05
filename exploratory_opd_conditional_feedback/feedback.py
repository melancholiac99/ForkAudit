"""Cross-question rank feedback on a complete rollout batch, before DP dispatch."""
import json
from pathlib import Path

import numpy as np
import torch


def features(s):
    lp=s.float()
    weights=(lp-lp.logsumexp(-1,keepdim=True)).exp()
    phi=torch.stack((lp.max(-1).values.exp(),-(weights*weights.clamp_min(1e-38).log()).sum(-1),lp.exp().sum(-1)),1)
    return phi,weights


def quantiles(x):
    return np.quantile(x,[0,.1,.25,.5,.75,.9,1]).tolist()


@torch.no_grad()
def feedback(s,t,questions,edges,step,arm,diagnose=False):
    if arm not in ('A','B','C') or s.shape!=t.shape or s.ndim!=2 or s.shape[1]!=16:
        raise ValueError('Expected aligned [valid positions, 16] log probabilities')
    if not torch.isfinite(s).all() or not torch.isfinite(t).all():
        raise ValueError('Nonfinite valid scores')
    order=s.argsort(dim=1,descending=True,stable=True)
    lp=s.gather(1,order)
    phi,weights=features(lp)
    x=phi.numpy()
    raw=(t-s).gather(1,order).float().numpy()
    q=np.asarray(questions)
    unique,inv=np.unique(q,return_inverse=True)
    if len(q)!=len(x) or len(unique)<8:raise ValueError('Insufficient independent questions')
    folds=np.empty(len(unique),dtype=int)
    folds[np.random.default_rng(42+step).permutation(len(unique))]=np.arange(len(unique))%2
    side=folds[inv]
    bins=np.stack([np.searchsorted(edges[:,j],x[:,j],side='right') for j in range(3)],1)
    key=bins@np.array([16,4,1])
    coarse=(bins//2)@np.array([4,2,1])
    levels=(key,coarse,bins[:,0]//2,np.zeros(len(x),dtype=int))
    rng=np.random.default_rng(20261205+step)
    donor=np.empty(len(q),dtype=np.int64)
    mu=np.empty_like(raw)
    log=[]
    for target in (0,1):
        src=np.where(side!=target)[0]
        pools=[{} for _ in levels]
        for lev,keys in enumerate(levels):
            for code in np.unique(keys[src]):
                positions=src[keys[src]==code]
                count=len(np.unique(q[positions]))
                pools[lev][int(code)]=(positions,count)
        for code in np.unique(key[side==target]):
            rows=np.where((side==target)&(key==code))[0]
            exact=pools[0].get(int(code),([],0))
            for lev,keys in enumerate(levels):
                candidates,nq=pools[lev].get(int(keys[rows[0]]),([],0))
                if nq>=4:break
            else:raise ValueError('Opposite fold lacks four donor questions')
            donor[rows]=rng.choice(candidates,len(rows),replace=True)
            mean=raw[candidates].mean(0,dtype=np.float64)
            mu[rows]=mean
            log.append(dict(fold=target,bucket=int(code),receivers=len(rows),receiver_questions=len(np.unique(q[rows])),
                            exact_states=len(exact[0]),exact_questions=exact[1],level=lev,pool_states=len(candidates),
                            pool_questions=nq,mean=mean.tolist()))
    if (q[donor]==q).any():raise AssertionError('Within-question donation')
    d={'A':raw,'B':raw[donor],'C':mu}[arm]
    w=weights.numpy()
    moments=lambda v:float((w*v*v).sum(1).mean(dtype=np.float64))
    delta=x-x[donor];delta[:,1]/=np.log(16)
    dist=np.linalg.norm(delta,axis=1)
    used,counts=np.unique(donor,return_counts=True)
    report=dict(step=step,arm=arm,positions=len(d),questions=len(unique),pools=log,
        fallback=sum(c['receivers'] for c in log if c['level'])/len(d),
        sparse_fraction=sum(c['level']>0 for c in log)/len(log),donor_distance=quantiles(dist),
        feature_distance_mean=dist.mean().item(),distinct_donors=len(used),use_quantiles=quantiles(counts),
        top16_mass=x[:,2].mean().item(),M=moments(d),original_M=moments(raw))
    if diagnose:
        random_donors=np.empty_like(donor)
        for i in (0,1):
            ix=np.where(side==i)[0]
            random_donors[ix]=rng.choice(np.where(side!=i)[0],len(ix))
        dx=x-x[random_donors];dx[:,1]/=np.log(16)
        report.update(unmatched_distance=quantiles(np.linalg.norm(dx,axis=1)),
            abs_mean=float(np.abs(d).mean()),abs_quantiles=quantiles(abs(d)),positive=float((d>0).mean()),
            negative=float((d<0).mean()),rank_mean=d.mean(0,dtype=np.float64).tolist(),
            weighted_mean=float((w*d).sum(1).mean()),rank_variance=d.var(0,dtype=np.float64).tolist(),
            bucket_feedback={str(k):d[key==k].mean(0,dtype=np.float64).tolist() for k in np.unique(key)})
    weighted=torch.tensor(d)*weights
    return torch.empty_like(weighted).scatter_(1,order,weighted),report,donor


def apply(batch,original,step,arm,edges_file,run_dir):
    mask=batch.batch['response_mask'].bool().cpu()
    s=batch.batch['student_top_k_log_probs'].detach().cpu()[mask]
    t=batch.batch['teacher_on_student_log_probs'].detach().cpu()[mask]
    q=np.asarray([item['index'] for item in batch.non_tensor_batch['extra_info']])
    questions=np.repeat(q,mask.sum(1).numpy())
    scores,report,_=feedback(s,t,questions,np.asarray(json.loads(Path(edges_file).read_text())['cuts']),step,arm,step==1)
    _,weights=features(s)
    torch.testing.assert_close(original.detach().cpu()[mask].float(),weights*(t-s),atol=2e-5,rtol=2e-5)
    with (Path(run_dir)/'feedback.jsonl').open('a') as out:
        out.write(json.dumps(report)+'\n')
    result=original.detach().clone()
    if arm!='A':result[mask.to(result.device)]=scores.to(result)
    return result
