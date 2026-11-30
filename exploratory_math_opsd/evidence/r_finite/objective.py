"""Finite group restoration, in temperature-scaled logit coordinates."""
import torch
from torch.nn import functional as F

T=1.1
CAP=.05


def log_mass(log_probs, mask):
    # Supply a finite dummy normalizer for empty sets; callers zero those rows.
    safe_mask=mask | ~mask.any(-1,keepdim=True)
    return log_probs.masked_fill(~safe_mask,-torch.inf).logsumexp(-1)


def correction(student,teacher,base):
    lp=(student.float()/T).log_softmax(-1)
    with torch.no_grad():
        lq=(teacher.float()/T).log_softmax(-1)
        l0=(base.float()/T).log_softmax(-1)
        mask=F.kl_div(lp.detach(),lq,reduction='none',log_target=True)>CAP
        has=mask.any(-1)
        lb0=log_mass(l0,mask)
        lu0=log_mass(l0,~mask)
        b0=lb0.exp()*has
        u0=lu0.exp()
        qu=log_mass(lq,~mask).exp()
    lb=log_mass(lp,mask)
    lu=log_mass(lp,~mask)
    binary=(b0*(lb0-lb)+u0*(lu0-lu)).masked_fill(~has,0)
    extra=qu*binary
    with torch.no_grad():
        b=lb.exp()*has
        cf=qu*(2*b-b0)
        stats=torch.stack([has.float(),b0,(lb-lb0).exp(),cf,2*qu*b,2*(-cf).clamp_min(0),binary,extra],dim=-1)
    return extra,stats,mask
