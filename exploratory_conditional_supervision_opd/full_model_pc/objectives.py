"""Fixed old-policy objective, temperature projection and raw endpoint scoring."""
import math
import sys

import torch

from inputs import CACHE, HERE, forward, load_model

sys.path.insert(0,str(HERE.parent/'functional_only'))
from functional import components

S0=.03580513411432603
GRID=(0.,.125,.25,.5,1.,1.5,2.)


def project(x,old):
    w=old.softmax(-1)
    z=old-(w*old).sum(-1,keepdim=True)
    centered=x-(w*x).sum(-1,keepdim=True)
    return centered-z*(w*z*centered).sum(-1,keepdim=True)/(w*z*z).sum(-1,keepdim=True).clamp_min(1e-20)


def gap(x,r):
    t,i,j=r['pairs'].T
    return x[t,i]-x[t,j]


def clipped(shift,a):
    ratio=shift.clamp(-20,20).exp()
    obj=torch.minimum(a*ratio,a*ratio.clamp(.8,1.2))
    return torch.where(a<0,torch.maximum(3*a,obj),obj)


def point(model,r):
    z=forward(model,r)
    raw=z.gather(-1,r['ids'])
    lp=raw-z.logsumexp(-1,keepdim=True)
    d=gap(project(raw.double()-r['old'],r['old'].double()),r)
    return lp,d


def norm(vector):
    return math.sqrt(sum(torch.linalg.vector_norm(x).item()**2 for x in vector))
