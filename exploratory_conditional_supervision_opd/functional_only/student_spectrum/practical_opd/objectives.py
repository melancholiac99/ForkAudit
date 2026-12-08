"""Fixed-prefix logit ascent gradients; teacher-supported tail is a union event."""
import torch

def signal(method, lp, lq, ids, sample=None):
    p = lp.exp()
    if method == "full":
        d = lq-lp
        return p*(d-(p*d).sum(1,keepdim=True))
    if method.startswith("st"):
        a = (lq-lp).gather(1,sample)
        return (-p*a).scatter_add_(1,sample,a)
    hp=lp.gather(1,ids)
    hq=lq.gather(1,ids)
    if method=="normalized":
        lw=hp.log_softmax(1)
        w=lw.exp()
        d=hq.log_softmax(1)-lw
        return torch.zeros_like(lp).scatter_(1,ids,w*(d-(w*d).sum(1,keepdim=True)))
    if method!="ta":
        raise ValueError(method)
    # Masked logsumexp remains finite even if the head mass rounds to one.
    tail=lq.scatter(1,ids,-torch.inf).logsumexp(1,keepdim=True)-lp.scatter(1,ids,-torch.inf).logsumexp(1,keepdim=True)
    d=tail.expand_as(lp).scatter(1,ids,hq-hp)
    return p*(d-(p*d).sum(1,keepdim=True))
