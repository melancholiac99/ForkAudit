"""Compare fixed fractional Adam preconditioning to normalized endpoint fusion."""
import sys
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'bf16_visibility'))
from audit import BASE, inputs, logp, load_net, snapshots, objective
from snapshot import ROOT


def norm(v):
    return v.norm(dtype=torch.float64).item()


def adaptive(m,v,step,meta,method,alpha):
    b1,b2=meta['betas']
    den=v.sqrt().div_((1-b2**step)**.5).add_(meta['eps'])
    a=m/den
    length=norm(a)
    if length==0:
        return a,0.
    if method=='fusion':
        candidate=m.mul((1-alpha)/norm(m)).add_(a,alpha=alpha/length)
    else:
        candidate=m/den.pow_(alpha)
    radius=meta['lr']*length/(1-b1**step)
    candidate.mul_(-radius/norm(candidate))
    return candidate,abs(norm(candidate)/radius-1)


def endpoint_scores(step,ids):
    folder=HERE.parent/'bf16_visibility'
    first=json.loads((folder/'forward.json').read_text())[str(step)]
    rest=json.loads((folder/('base_holdout.json' if step==1 else 'mid_holdout.json')).read_text())
    fp=json.loads((HERE.parent/'fusion'/f'step{step}.json').read_text())['arms']
    order=first['qids']+rest['qids']
    assert len(set(order))==len(ids)==32 and set(order)==set(ids)
    result={}
    for arm,k in [('adam','1.0'),('graft','0.0')]:
        initial=np.subtract(first['scores']['bf16_'+arm], first['scores']['bf16_old']).tolist()
        bf=initial+rest['bf16_'+arm]
        result['bf16_'+arm]=np.array([bf[order.index(q)] for q in ids])
        result['fp32_'+arm]=np.array(fp[k]['finite'])
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(6)
    rows=inputs()
    ids=[str(r['qid']) for r in rows]
    teacher=load_net(BASE.parent/'teacher','cpu')
    # Keep teacher scores on the fixed student support once the old state is loaded.
    tq=[logp(teacher,r) for r in rows]
    del teacher
    model=load_net(BASE,'cpu')
    rng=np.random.default_rng(42)
    draws=rng.integers(32,size=(10000,32))
    for step in (1,25):
        dest=HERE/f'step{step}.json'
        if dest.exists():continue
        _,old,_,mom,var=snapshots(step,'cpu')
        meta=json.loads((ROOT/f'formal/snapshots/{step}/0.json').read_text())
        for n,p in model.named_parameters():
            p.copy_(old.get_parameter(n))
        pairs=[logp(model,r).topk(16) for r in rows]
        adv=[p.double().softmax(1)*(t.gather(1,ix)-p).double() for (p,ix),t in zip(pairs,tq)]
        def gains():
            values=[]
            for r,(lp,ix),a in zip(rows,pairs,adv):
                shift=(logp(model,r).gather(1,ix)-lp).double()
                values.append((objective(shift,a)-a).sum(1).mean().item())
            return np.array(values)
        for p in model.parameters():p.copy_(p.bfloat16())
        old_bf=gains()
        scores=endpoint_scores(step,ids)
        cosine={'graft':1.}
        mismatch=0.
        for arm,alpha in [('adam',1.),('fusion',.25)]+[(str(k),k) for k in (.05,.1,.25,.5)]:
            dot=0.;total=0.
            for n,p in model.named_parameters():
                m=mom.get_parameter(n)
                delta,err=adaptive(m,var.get_parameter(n),step,meta,arm,alpha)
                length=norm(delta)
                if length:
                    prod=sum(torch.dot(a.double(),b.double()).item() for a,b in
                             zip(delta.flatten().split(1<<20),m.flatten().split(1<<20)))
                    dot-=prod*(length/norm(m))
                    total+=length**2
                mismatch=max(mismatch,err)
                if arm!='adam':p.copy_(old.get_parameter(n)).mul_(1-meta['lr']*meta['wd']).add_(delta)
                del delta
            cosine[arm]=dot/total
            if arm!='adam':
                scores['fp32_'+arm]=gains()
                for p in model.parameters():p.copy_(p.bfloat16())
                scores['bf16_'+arm]=gains()-old_bf
            print(step,arm,flush=True)
        ref=json.loads((HERE.parent/'fusion'/f'step{step}.json').read_text())['arms']['0.25']['finite']
        error=float(np.abs(scores['fp32_fusion']-ref).max())
        assert mismatch<1e-5 and error<3e-5
        diffs={}
        for prec in ('fp32','bf16'):
            for alpha in ('.05','.1','.25','.5'):
                for other in ('graft','fusion'):
                    d=scores[prec+'_'+str(float(alpha))]-scores[prec+'_'+other]
                    diffs[prec+'_'+alpha+'-'+other]=[d.mean(),*np.quantile(d[draws].mean(1),[.025,.975])]
        data=dict(step=step,qids=ids,cosine=cosine,means={k:v.mean() for k,v in scores.items()},
                  per_question={k:v.tolist() for k,v in scores.items()},paired=diffs,
                  max_radius_error=mismatch,max_fusion_archive_error=error)
        tmp=dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
        tmp.replace(dest)


if __name__=='__main__':
    main()
