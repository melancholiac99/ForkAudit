import math
import re
from collections import defaultdict
import torch


def length(x):
    return torch.linalg.vector_norm(x,dtype=torch.float64).item()


def dot(x,y):
    return sum(a.double().dot(b.double()).item() for a,b in
               zip(x.reshape(-1).split(1<<20),y.reshape(-1).split(1<<20)))


def innovation(m,old,den):
    """Return unnormalized moment-like directions, preserving the old projection."""
    old_norm=length(old)
    m_norm=length(m)
    if not old_norm or not m_norm:
        return m,m,0.
    axis=old/old_norm
    proj=dot(m,axis)
    e=m-axis*proj
    en=length(e)
    if en<1e-6*m_norm:
        return m,m,en/m_norm
    adaptive=e/den
    adaptive-=axis*dot(adaptive,axis)
    an=length(adaptive)
    if not an:
        return m,m,en/m_norm
    adaptive*=en/an
    blend=e+adaptive
    bn=length(blend)
    blend=blend*(en/bn) if bn else e
    p=axis*proj
    for v in (adaptive,blend):
        assert abs(dot(axis,v))<2e-6*m_norm
    return p+adaptive,p+blend,en/m_norm


def transfers(stats,score,sign):
    groups=defaultdict(list)
    for n,s in stats.items():
        groups[(re.sub(r'layers\.\d+\.', 'layers.*.',n),tuple(s['shape']))].append(n)
    result={n:1. for n in stats}
    for members in groups.values():
        order=sorted(members,key=lambda n:(stats[n]['r'],n))
        for x,y in zip(order[0::2],order[1::2]):
            a,b=stats[x]['r'],stats[y]['r']
            if not a or b>2*a or stats[x][score]==stats[y][score]:
                continue
            # Positive angle increases x and decreases y.
            angle=min(.1,.5*math.atan2(a,b),.5*math.atan2(b,a))*sign
            if stats[x][score]<stats[y][score]:
                angle=-angle
            c,s=math.cos(angle),math.sin(angle)
            result[x]=(a*c+b*s)/a
            result[y]=(b*c-a*s)/b
    return result
