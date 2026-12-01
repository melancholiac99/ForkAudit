"""Detached projection in temperature-scaled logit coordinates."""
import torch

T=1.1
FIELDS=('has','conflict','projected','p_A','q_A','entropy','full_kl','clipped_kl',
        'cos_before','cos_after','cos_defined','correction_l1','group_l1','correction_l2',
        'group_l2','new_l2','old_l2','migration_error','fit_violation','sum_error',
        'fit_dot_after','ratio','ratio_defined','fp64','perp_norm2','coef')


def dot(a,b):
    return (a*b).sum(-1)


def unit_cos(a,b):
    den=a.norm(dim=-1)*b.norm(dim=-1)
    return dot(a,b)/torch.where(den>0,den,1.),den>0


def compute(z,t,mask):
    lp=z.log_softmax(-1)
    lq=t.log_softmax(-1)
    q,p=lq.exp(),lp.exp()
    has=mask.any(-1)
    # For empty A make its normalizer finite before setting all its entries to zero.
    la=lp.masked_fill(~(mask | ~has[:,None]),-torch.inf).logsumexp(-1)
    lu=lp.masked_fill(mask,-torch.inf).logsumexp(-1)
    qu=q.masked_fill(mask,0).sum(-1)
    b=p.masked_fill(~mask,0).sum(-1)
    pa=(lp.masked_fill(~mask,-torch.inf)-la[:,None]).exp()
    pu=(lp.masked_fill(mask,-torch.inf)-lu[:,None]).exp()
    w=pu-pa
    gu=q.masked_fill(mask,0)-qu[:,None]*pu
    if z.dtype==torch.float64:
        # Compute tiny within-U differences without subtracting two near-unit
        # probabilities at the dominant token. Its value is exactly minus the
        # sum over the other U coordinates. Normalize using pairwise sums.
        def normalized(scores):
            weights=(scores-scores.amax(-1,keepdim=True)).exp()
            return weights/weights.sum(-1,keepdim=True)
        p,q=normalized(z),normalized(t)
        pu=normalized(z.masked_fill(mask,-torch.inf))
        pa=normalized(z.masked_fill(~(mask | ~has[:,None]),-torch.inf)).masked_fill(~mask,0.)
        qu=q.masked_fill(mask,0).sum(-1)
        b=p.masked_fill(~mask,0).sum(-1)
        w=pu-pa
        gu=q.masked_fill(mask,0)-qu[:,None]*pu
        pivot=pu.argmax(-1,keepdim=True)
        others=gu.scatter(1,pivot,0.)
        gu=others.scatter(1,pivot,-others.sum(-1,keepdim=True))
    gu=torch.where(has[:,None],gu,q-p)
    gg=(qu*b)[:,None]*w
    prod=dot(gu,gg)
    active=has & (prod<0)
    perp=gu-(dot(gu,w)/dot(w,w))[:,None]*w
    den=dot(perp,perp)
    coef=-prod/torch.where(active,den,1.)
    delta=torch.where(active[:,None],coef[:,None]*perp,0.)
    v=gg+delta
    old=gu+gg
    new=gu+v
    before,defined=unit_cos(gu,gg)
    after,_=unit_cos(gu,v)
    n0,n1=old.norm(dim=-1),new.norm(dim=-1)
    ratio=n1/torch.where(n0>0,n0,1.)
    mres=dot(w,v)-dot(w,gg)
    fit=dot(gu,v)
    elements=q*(lq-lp)
    original=torch.where(has[:,None],q.masked_fill(mask,0)-qu[:,None]*p,q-p)
    stats=torch.stack([has,active,delta.abs().amax(-1)>0,b,q.masked_fill(~mask,0).sum(-1),
        -dot(p,lp),elements.sum(-1),elements.clamp(max=.05).sum(-1),before,after,defined,
        delta.abs().sum(-1),gg.abs().sum(-1),delta.norm(dim=-1),gg.norm(dim=-1),n1,n0,
        mres.abs(),(-fit).clamp_min(0),new.sum(-1).abs(),fit,ratio,n0>0,torch.full_like(b,z.dtype==torch.float64),
        torch.where(active,den,0.),torch.where(active,coef,0.)],dim=1)
    eps=torch.finfo(z.dtype).eps
    bad=(~stats.isfinite().all(-1) | ~new.isfinite().all(-1) |
         (active & (den<=64*eps*dot(gu,gu))) |
         (mres.abs()>64*eps*w.norm(dim=-1)*(gg.norm(dim=-1)+v.norm(dim=-1))) |
         (fit < -64*eps*gu.norm(dim=-1)*v.norm(dim=-1)) |
         (new.sum(-1).abs()>64*eps*(1+new.abs().sum(-1))) |
         ((old-original).abs().amax(-1)>64*eps) | ((n0==0)&(n1>0)))
    return new,stats,bad


def rows(student,teacher):
    z=student.float()/T if student.dtype!=torch.float64 else student/T
    with torch.no_grad():
        t=teacher.to(z.dtype)/T
        detached=z.detach()
        lq=t.log_softmax(-1)
        mask=lq.exp()*(lq-detached.log_softmax(-1))>.05
        d,stats,bad=compute(detached,t,mask)
        if bad.any():
            direction,measures,failed=compute(detached[bad].double(),t[bad].double(),mask[bad])
            if failed.any():
                import os
                from pathlib import Path
                directory=os.environ.get('OPSD_OUTPUT')
                if directory:
                    path=Path(directory)/('failed-projection-'+os.environ.get('RANK','local')+'.pt')
                    torch.save(dict(z=detached[bad][failed].cpu(),t=t[bad][failed].cpu(),mask=mask[bad][failed].cpu(),stats=measures[failed].cpu()),path)
                raise ArithmeticError(f'TCR unresolved geometry after FP64 recomputation: {int(failed.sum())} rows')
            d[bad]=direction.to(z.dtype)
            stats[bad]=measures.to(z.dtype)
            assert torch.isfinite(d[bad]).all() and torch.isfinite(stats[bad]).all()
    return -(d*z).sum(-1),stats,d,mask
