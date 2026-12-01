"""Detached logit updates; raw-logit derivatives include 1/T exactly once."""
import math
import torch
from torch.nn import functional as F

T=1.1
ARMS={'R-NearRepel':(1,0),'R-FarRepel':(0,1)}

@torch.no_grad()
def components(z,target,override=None):
    lp=z.log_softmax(-1)
    lq=(target/T).log_softmax(-1)
    p,q=lp.exp(),lq.exp()
    element=F.kl_div(lp,lq,log_target=True,reduction='none')
    mask=element>.05 if override is None else override
    near=mask & ((lq-lp)<math.log(2))
    far=mask & ~near
    u=~mask
    def conditional(m,log):
        masslog=log.masked_fill(~m,-torch.inf).logsumexp(-1,keepdim=True)
        safe=torch.where(masslog.isfinite(),masslog,0.)
        return (log-safe).masked_fill(~m,-torch.inf).exp(),masslog
    _,lu=conditional(u,lp)
    valid=lu>=math.log(1e-6)
    safe_lu=torch.where(valid,lu,0.)
    pu=(lp-safe_lu).masked_fill(~(u&valid),-torch.inf).exp()
    pa,_=conditional(mask,lp)
    retained=q*u
    Q=retained.sum(-1,keepdim=True)
    def mass(x,m):return (x*m).sum(-1,keepdim=True)
    mn,mf=mass(p,near),mass(p,far)
    gu=retained-Q*pu
    gn=Q*(mn*pu-p*near)
    gf=Q*(mf*pu-p*far)
    gu,gn,gf=(torch.where(valid,v,0.) for v in (gu,gn,gf))
    return gu,gn,gf,dict(valid=valid,mask=mask,near=near,far=far,p=p,q=q,Q=Q,pu=pu,pa=pa,mn=mn,mf=mf,lp=lp,lq=lq,lu=safe_lu,element=element)

def rows(student,teacher,arm,check=False):
    z=student/T
    gu,gn,gf,h=components(z.detach(),teacher.detach())
    ln,lf=ARMS[arm]
    d=gu+ln*gn+lf*gf
    with torch.no_grad():
        v=h['valid']; a=h['mask']; n=h['near']; f=h['far']; Q=h['Q']; p=h['p'];q=h['q']
        w=h['pu']-h['pa']; original=gu+gn+gf
        eligible=a.any(-1,keepdim=True)&v
        def sm(x):return x.double().sum()
        def add(key,x):stats[key]=sm(x)
        stats={}
        for key,x in [('valid',v),('nonempty_A',a.any(-1)),('has_N',n.any(-1)),('has_F',f.any(-1)),('size_N',n),('size_F',f),
                      ('pN',h['mn']),('pF',h['mf']),('qN',q*n),('qF',q*f),
                      ('budget_N',Q*h['mn']*v),('budget_F',Q*h['mf']*v),('budget_active',Q*(ln*h['mn']+lf*h['mf'])*v),
                      ('entropy',-(p*h['lp']).sum(-1)),('teacher_FKL',h['element'].sum(-1)),('clipped_KL',h['element'].clamp(max=.05).sum(-1)),
                      ('migration_count',eligible)]:add(key,x)
        logQ=h['lq'].masked_fill(a,-torch.inf).logsumexp(-1,keepdim=True)
        cond=((q*(~a))/torch.where(Q>0,Q,1.)*(h['lq']-torch.where(v,logQ,0.)-h['lp']+h['lu'])).sum(-1,keepdim=True)
        add('conditional_KL',torch.where(v,cond,0.))
        for key,g in [('U',gu),('N',gn),('F',gf),('active',d),('original',original)]:
            add(key+'_L1',g.abs().sum(-1));add(key+'_L2',g.norm(dim=-1))
            m=torch.where(eligible,(w*g).sum(-1,keepdim=True),0.)
            add('M_'+key,m);add('abs_M_'+key,m.abs())
        norm=original.norm(dim=-1); defined=norm>0
        add('norm_ratio_count',defined)
        add('norm_ratio',(d.norm(dim=-1)/torch.where(defined,norm,1.))*defined)
        if check:
            atol=4e-6
            assert torch.equal(n|f,a) and not (n&f).any()
            for g in (gn,gf):assert g.sum(-1).abs().max()<atol
            torch.testing.assert_close(original,torch.where(v,q*(~a)-Q*p,0.),atol=atol,rtol=1e-5)
            for active,inactive in ((gu+gn,f),(gu+gf,n)):
                assert (active*inactive).abs().max()==0
                size=active.abs().sum(-1)
                assert (gu.abs().sum(-1)-size).max()<atol and (size-original.abs().sum(-1)).max()<atol
            torch.testing.assert_close((gu+gn)+(gu+gf),gu+original,atol=atol,rtol=1e-5)
        names=list(stats)
        values=torch.stack(list(stats.values()))
        assert values.isfinite().all()
    return -(d.detach()*z).sum(-1),values,names
