import math

import torch


def entropy_terms(lp):
    lw = lp[:, :16].log_softmax(-1)
    h = -math.log(16) - lw
    return h, h - (lw.exp()*h).sum(-1,keepdim=True)


def components(a, lp, tail):
    w = lp[:, :16].softmax(-1)
    mu = a.sum(-1,keepdim=True)
    rel = a-w*mu
    mass = torch.cat(((w-lp[:,:16].exp())*mu, -tail*mu),-1)
    rel = torch.cat((rel,torch.zeros_like(mu)),-1)
    return rel, mass, rel+mass


def noise(a0, ac, lp, gen):
    p = lp[:,:16].exp()
    ga = a0 - p*a0.sum(-1,keepdim=True)
    gc = ac - p*ac.sum(-1,keepdim=True)
    axis = ga-ga.mean(-1,keepdim=True)
    norm = axis.norm(dim=-1,keepdim=True)
    valid = norm > 64*torch.finfo(ga.dtype).eps*ga.norm(dim=-1,keepdim=True)
    axis = torch.where(valid,axis/norm.clamp_min(1e-300),0.)
    aligned = gc.mean(-1,keepdim=True)+(gc*axis).sum(-1,keepdim=True)*axis
    remainder = gc-aligned
    u = torch.randn(gc.shape,device=gc.device,dtype=gc.dtype,generator=gen)
    u = u-u.mean(-1,keepdim=True)
    u = u-(u*axis).sum(-1,keepdim=True)*axis
    u = torch.nn.functional.normalize(u,dim=-1)
    randomized = u*remainder.norm(dim=-1,keepdim=True)
    return aligned+randomized+p*ac.sum(-1,keepdim=True),valid, remainder,randomized


def breaking(lp,t,fit,tail,gen):
    q=t.exp()
    w=lp[:,:16].softmax(-1)
    def grad(l):
        return components(w*(l[:,:16]-lp[:,:16]),lp,tail)[2]
    a,c=grad(t),grad(fit)
    def metrics(g):
        return (g-a).norm(dim=-1)/a.norm(dim=-1).clamp_min(1e-30),torch.nn.functional.cosine_similarity(g,a,dim=-1,eps=1e-30)
    ref,cos=metrics(c)
    wanted=(q*(t-fit)).sum(-1,keepdim=True).clamp_min(0.)
    best=torch.full_like(ref,torch.inf)
    result=t.clone()
    for _ in range(8):
        v=torch.randn(t.shape,dtype=t.dtype,device=t.device,generator=gen)
        v-= (q*v).sum(-1,keepdim=True)
        def cost(x):
            return (t+x*v).logsumexp(-1,keepdim=True)-x*(v*q).sum(-1,keepdim=True)
        lo=torch.zeros_like(wanted)
        hi=torch.ones_like(lo)
        for _ in range(120):
            mask=cost(hi)<wanted
            if not mask.any(): break
            hi=torch.where(mask,2*hi,hi)
        if (cost(hi)<wanted).any(): raise ArithmeticError('unbracketed teacher KL')
        for _ in range(42):
            mid=(lo+hi)/2
            lower=cost(mid)<wanted
            lo,hi=torch.where(lower,mid,lo),torch.where(lower,hi,mid)
        trial=(t+(lo+hi)*.5*v).log_softmax(-1)
        err,sim=metrics(grad(trial))
        score=((err-ref)/(.01+ref)).square()+(sim-cos).square()
        chosen=score<best
        result=torch.where(chosen[:,None],trial,result)
        best=torch.minimum(best,score)
    return result
