"""Stream derivative measurements. Call with cached teacher, base and checkpoint log probabilities."""
import numpy as np
import torch


def compute(lq,lp,a0):
    p,q=lp.exp(),lq.exp()
    lr=lq-lp
    a=q*lr>.05
    bounds=[float(np.log(x)) for x in (1,1.5,2,5,20,np.inf)]
    bands=[a & (lr>=lo)&(lr<hi) for lo,hi in zip(bounds,bounds[1:])]
    near=bands[0]|bands[1]
    far=a&~near
    def mass(x,m):return (x*m).sum(-1,keepdim=True)
    qu=mass(q,~a)
    pu=p*(~a)/mass(p,~a)
    p0u=p*(~a0)/mass(p,~a0)
    q0u=q*(~a0)/mass(q,~a0)
    ti=q.argmax(-1)
    si=p.argmax(-1)
    j=p.scatter(1,ti[:,None],-1.).argmax(-1)
    r=torch.arange(len(p),device=p.device)
    obs={}
    def record(label,d):
        mean=(p*d).sum(-1,keepdim=True)
        centered=d-mean
        vals=torch.stack((-(p*lp*centered).sum(-1),2*(p.square()*centered).sum(-1),
                          p[r,si]*centered[r,si],d[r,ti]-d[r,j],
                          2*(p0u.square()*(d-(p0u*d).sum(-1,keepdim=True))).sum(-1)),1)
        obs[label]=vals
        return vals
    full=record('full',q-p)
    clipped=record('R',q*(~a)-qu*p)
    for label,m in [('near',near),('far',far),*((f'bin{i}',v) for i,v in enumerate(bands))]:
        correction=mass(q,m)*p-q*m
        record('clip_'+label,correction)
        record('rep_'+label,qu*(mass(p,m)*pu-p*m))
        obs['clip_'+label+'_norm']=torch.stack([correction.abs().sum(-1),correction.norm(dim=1)],1)
    rep=record('rep',qu*(pu*mass(p,a)-p*a))
    errors=[(clipped-full-obs['clip_near']-obs['clip_far']).abs(),
            (rep-obs['rep_near']-obs['rep_far']).abs()]
    for prefix in ('rep','clip'):
        errors.append((sum(obs[f'{prefix}_bin{i}'] for i in range(5))-obs[f'{prefix}_near']-obs[f'{prefix}_far']).abs())
    err=torch.stack(errors).amax().item()
    assert err<2e-12,err
    obs['audit']=torch.stack((a0.any(-1),p0u.square().sum(-1),q0u.square().sum(-1)),1)
    fields=[]
    arrays=[]
    for name,v in obs.items():
        keys=(('fixed_valid','fixed_Cp','fixed_Cq') if name=='audit' else
              ('l1','l2') if name.endswith('_norm') else ('entropy','concentration','top1','margin','fixed_Cp'))
        fields.extend(f'{name}.{key}' for key in keys)
        arrays.append(v)
    return fields,torch.cat(arrays,1).cpu().numpy(),err
