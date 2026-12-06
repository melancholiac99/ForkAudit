import sys
import time
import torch
from experiment import D, groups, seeds, kl, basis, load_rows, center, save

def optimize(s,t,b):
    # The dual gradient is the discrepancy of projected vocabulary moments.
    s,t,b=s.double(),t.double(),b.double()
    b=b.contiguous()
    c=center(t-s)@b.T
    lp=t.log_softmax(-1)
    q=lp.exp()
    target=q@b.T
    const=(q*(lp-s)).sum(1)
    def value(c):
        return (s+c@b).logsumexp(1)-(c*target).sum(1)+const
    initial=value(c)
    eye=torch.eye(len(b),device=b.device,dtype=b.dtype)
    for it in range(100):
        p=(s+c@b).softmax(-1)
        mu=p@b.T
        grad=mu-target
        hess=(b[None,:,:]*p[:,None,:])@b.T-mu[:,:,None]*mu[:,None,:]
        step=torch.linalg.solve(hess+1e-12*eye,grad.unsqueeze(-1)).squeeze(-1)
        dec=(grad*step).sum(1)
        done=(grad.abs().amax(1)<1e-9)&(dec<1e-9)
        if done.all(): break
        step[done]=0
        alpha=torch.ones_like(dec)
        old=value(c)
        for _ in range(48):
            new=c-alpha[:,None]*step
            bad=value(new)>old-1e-4*alpha*dec+1e-13
            if not bad.any(): break
            alpha[bad]*=.5
        c=new
    grad=((s+c@b).softmax(-1)-q)@b.T
    fitted=kl(t,s+c@b)
    assert (fitted<=initial+1e-9).all() and fitted.isfinite().all()
    return initial.tolist(),fitted.tolist(),grad.abs().amax(1).tolist(),it+1,done.tolist()

@torch.inference_mode()
def run(g,f):
    start=time.monotonic()
    s,t,names=load_rows(g,f)
    selected=[names.index(n)+16 for n in dict.fromkeys(names)]
    s,t=s[selected],t[selected]
    out={'base':kl(t,s).tolist(),'names':[names[i] for i in selected]}
    for n in [f'head{i}' for i in seeds]+[f'{kind}_{src}' for src in groups for kind in ('delta','logits')]:
        b=basis(n,f)
        for k in (16,64):
            vals=optimize(s,t,b[:k])
            out[f'{n}:{k}']=dict(zip(['euclidean','optimized','grad_inf','iterations','converged'],vals))
    out['seconds']=time.monotonic()-start
    save(D/f'oracle_{g}_{f}.json',out)
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
