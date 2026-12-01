"""Full-vocabulary constant shifts in temperature-scaled logit coordinates."""
import torch

T=1.1
FIELDS=('has','size_A','p_A','q_A','entropy','full_kl','clipped_kl','conditional_kl',
        'g_l1','v_l1','g_l2','v_l2','old_l2','new_l2','cos','cos_defined','ratio','ratio_defined',
        'migration_error','zero_sum_error','group_sum_error','original_error','kappa')


@torch.no_grad()
def directions(z,t):
    lp=z.log_softmax(-1)
    lq=t.log_softmax(-1)
    p,q=lp.exp(),lq.exp()
    kl=q*(lq-lp)
    a=kl>.05
    has=a.any(-1,keepdim=True)
    def conditional(logp,mask):
        masked=logp.masked_fill(~mask,-torch.inf)
        norm=masked.logsumexp(-1,keepdim=True)
        safe=torch.where(mask.any(-1,keepdim=True),norm,0.)
        return (masked-safe).exp(),safe
    pu,lpu=conditional(lp,~a)
    pa,lpa=conditional(lp,a)
    qu,lqu=conditional(lq,~a)
    mass_u=lqu.exp()
    b=lpa.exp()*has
    w=pu-pa
    gu=q.masked_fill(a,0)-mass_u*pu
    gu=torch.where(has,gu,q-p)
    gg=mass_u*b*w
    kappa=(w*gg).sum(-1,keepdim=True)
    n=a.sum(-1,keepdim=True)
    vg=kappa*(n.to(z.dtype)/z.shape[-1]-a.to(z.dtype))
    old=gu+gg
    new=gu+vg
    return new,old,vg,gg,w,a,kl,dict(p=p,q=q,lp=lp,lq=lq,lpu=lpu,lqu=lqu,qu=qu,
        b=b,has=has,n=n,kappa=kappa,mass_u=mass_u)


def rows(student,teacher):
    dtype=torch.float64 if student.dtype==torch.float64 else torch.float32
    z=student.to(dtype)/T
    with torch.no_grad():
        d,old,v,g,w,a,kl,h=directions(z,teacher.to(dtype)/T)
        n0,n1=old.norm(dim=-1),d.norm(dim=-1)
        valid=n0>0
        cvalid=valid&(n1>0)
        def flat(k):return h[k].squeeze(-1)
        conditional_kl=(h['qu']*((h['lq']-h['lqu'])-(h['lp']-h['lpu']))).sum(-1)
        reference=h['q'].masked_fill(a,0)-h['mass_u']*h['p']
        reference=torch.where(h['has'],reference,h['q']-h['p'])
        stats=torch.stack([flat('has'),flat('n'),flat('b'),h['q'].masked_fill(~a,0).sum(-1),
            -(h['p']*h['lp']).sum(-1),kl.sum(-1),kl.clamp(max=.05).sum(-1),conditional_kl,
            g.abs().sum(-1),v.abs().sum(-1),g.norm(dim=-1),v.norm(dim=-1),n0,n1,
            (d*old).sum(-1)/torch.where(cvalid,n0*n1,1.),cvalid,n1/torch.where(valid,n0,1.),valid,
            ((v*w).sum(-1)-flat('kappa')).abs(),d.sum(-1).abs(),v.sum(-1).abs(),
            (reference-old).abs().amax(-1),flat('kappa')],dim=1)
        if not torch.isfinite(stats).all() or not d.isfinite().all():
            raise ArithmeticError('Nonfinite full-vocabulary MassOnly direction or diagnostics')
    return -(d*z).sum(-1),stats,d,a
