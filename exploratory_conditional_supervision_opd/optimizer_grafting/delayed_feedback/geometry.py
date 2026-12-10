"""Compare unit update directions and their projected Adam components."""
import torch


def transfer(source, full):
    g, a, radius = source
    h, b, new_radius = full
    if min(radius, new_radius) <= 0:
        return dict(graft=None, adam=None, correction=None)
    def parts(v):
        return v.reshape(-1).split(1<<20)
    def dot(x, y):
        return sum(torch.dot(i.double(), j.double()).item() for i,j in zip(parts(x), parts(y)))
    cs, cf = dot(g,a)/dot(g,g), dot(h,b)/dot(h,h)
    norms = [0., 0., 0.]
    for i,j,k,l in zip(parts(g),parts(a),parts(h),parts(b)):
        u = j.double()-cs*i.double()
        v = l.double()-cf*k.double()
        for index, pair in enumerate(((u,u),(v,v),(u,v))):
            norms[index] += torch.dot(*pair).item()
    x,y,xy = norms
    return dict(graft=dot(g,h)/(dot(g,g)*dot(h,h))**.5,
                adam=dot(a,b)/(dot(a,a)*dot(b,b))**.5,
                correction=xy/(x*y)**.5 if min(x,y)>1e-12 else None,
                source_correction_norm=x**.5, full_correction_norm=y**.5)
