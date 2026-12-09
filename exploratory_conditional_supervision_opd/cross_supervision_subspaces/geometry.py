"""Exact Gram spectra, two-sided cross-supervision transfer and signed mode coefficients."""
import json
import math
import sys
from itertools import combinations
import numpy as np
import torch
from weights import CACHE,HERE,Weights

ARMS='ACGFR'
KS=(4,16,32)
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'


def spectrum(x):
    m,n=x.shape
    y=x.to(DEVICE)
    small=y.T@y if m>=n else y@y.T
    vals,b=torch.linalg.eigh(small)
    vals=vals.flip(0).clamp_min(0)
    k=min(128,len(vals))
    s=vals[:k].sqrt()
    b=b[:,-k:].flip(1)
    other=(y@b if m>=n else y.T@b)/s.clamp_min(1e-25)
    u,v=(other,b) if m>=n else (b,other)
    total=float(small.diag().double().sum())
    assert total>0 and abs(float(vals.double().sum())/total-1)<1e-4
    kcheck=min(32,k)
    orth=max(float((q[:,:kcheck].T@q[:,:kcheck]-torch.eye(kcheck,device=q.device)).abs().max()) for q in (u,v))
    assert orth<.005,orth
    return (u,v),dict(singular=vals.sqrt().cpu().tolist(),energy=total,orth_error=orth)


def consensus(spaces,k):
    out=[]
    for side in (0,1):
        q=torch.cat([s[side][:,:k] for s in spaces],1)
        ev,b=torch.linalg.eigh(q.T@q)
        out.append((q@b[:,-k:])/ev[-k:].sqrt())
    return out


def cross(s,target,k):
    return s[0][:,:k].T@(target.to(DEVICE)@s[1][:,:k])


def capture(s,target,k):
    return float(cross(s,target,k).square().sum())


def overlap(a,b,k):
    return [float((x[:,:k].T@y[:,:k]).square().sum())/k for x,y in zip(a,b)]


def compact(uv,coeff):
    return [uv[0][:,:len(coeff)].cpu(),coeff.cpu(),uv[1][:,:len(coeff)].cpu()]


def matrix(name,w):
    base=w.get('B',name).float()
    mats={t:w.get(t,name).float()-base for t in (*ARMS,'A25','C25')}
    for t in 'ACG':
        mats[t+'b']=(mats[t]+base).bfloat16().float()-base
    for t in 'AC':
        mats[t+'late']=mats[t]-mats[t+'25']
    if base.numel()<50_000_000:
        mats={t:x.to(DEVICE) for t,x in mats.items()}
    mats['B']=base
    b={};stat={}
    for tag,x in mats.items():
        b[tag],stat[tag]=spectrum(x)
    result=dict(shape=list(base.shape),spectra=stat,transfer={},overlap={},sensitivity={},temporal={})
    for x,y in combinations(ARMS,2):
        result['overlap'][x+y]={k:overlap(b[x],b[y],k) for k in KS}
    for t in ARMS:
        sources=[s for s in ARMS if s!=t]
        for k in KS:
            con=consensus([b[s] for s in sources],k)
            energies={s:capture(b[s],mats[t],k) for s in sources+['B']}
            core=cross(con,mats[t],k)
            energies['common']=float(core.square().sum())
            energies['oracle']=sum(s*s for s in stat[t]['singular'][:k])
            result['transfer'][f'{t}_{k}']=energies
            if k==16:
                result.setdefault('signed',{})[t]={s:float(torch.nn.functional.cosine_similarity(core.flatten(),cross(con,mats[s],k).flatten(),dim=0)) for s in sources}
            if t=='A' and k==16:
                factors={'common':compact(con,core),'F':compact(b['F'],cross(b['F'],mats[t],k)),
                         'oracle':compact(b[t],cross(b[t],mats[t],k))}
    for label,t,ss in [('nativeCG','A',['C','G']),('roundCG','Ab',['Cb','Gb']),
                       ('roundAll','Ab',['Cb','Gb','F','R'])]:
        k=16
        result['sensitivity'][label]=dict(cap=capture(consensus([b[s] for s in ss],k),mats[t],k),
            oracle=sum(v*v for v in stat[t]['singular'][:k]),total=stat[t]['energy'])
    for t in 'AC':
        x=mats[t+'late']
        result['temporal'][t]={s:capture(b[s+'25'],x,16) for s in 'AC'}
        result['temporal'][t].update(total=stat[t+'late']['energy'],oracle=sum(v*v for v in stat[t+'late']['singular'][:16]))
    k=min(128,*base.shape)
    a=torch.tensor(stat['A']['singular'][:k],device=DEVICE)
    vals=torch.stack([cross(b['A'],mats[s],k).diag()/math.sqrt(stat[s]['energy']) for s in 'CGFR'])
    result['modes']={s:v.cpu().tolist() for s,v in zip('CGFR',vals)}
    strength=vals.amin(0)
    bands=torch.arange(16,64,device=DEVICE).reshape(16,3)
    amp=a[bands].square().mean(1).sqrt()
    for kind,choice in [('stable',strength[bands].argmax(1)),('unstable',strength[bands].argmin(1))]:
        tail=bands.gather(1,choice[:,None]).flatten()
        idx=torch.cat((torch.arange(16,device=DEVICE),tail))
        factors[kind]=[b['A'][0][:,idx].cpu(),torch.diag(torch.cat((a[:16],amp))).cpu(),b['A'][1][:,idx].cpu()]
        result[kind+'_tail']=(tail+1).cpu().tolist()
    # The same 64 axes and per-triplet norm in all intensity arms.
    # Store one basis and only small per-arm coefficient vectors.
    factors['axes64']=[x[:,:64].contiguous().cpu() for x in b['A']]
    order=strength[bands].argsort(dim=1,stable=True)
    for label,weights in [('high',(0.5,1.,1.5)),('low',(1.5,1.,.5)),('plain',(1.,1.,1.))]:
        band_amp=a[bands].clone()
        mult=torch.empty_like(band_amp)
        mult.scatter_(1,order,torch.tensor(weights,device=DEVICE).expand_as(mult))
        revised=band_amp*mult
        revised*=band_amp.norm(dim=1,keepdim=True)/revised.norm(dim=1,keepdim=True)
        torch.testing.assert_close(band_amp.norm(dim=1),revised.norm(dim=1))
        factors[label]=torch.cat((a[:16],revised.flatten())).cpu()
    return result,factors


def main():
    torch.set_float32_matmul_precision('highest')
    w=Weights(['B',*ARMS,'A25','C25'])
    keys=sorted(k for k in w.files['B'] if k.endswith('.weight') and ('proj.weight' in k or k in ('lm_head.weight','model.embed_tokens.weight')))
    keys.sort(key=lambda k: ('layers.' not in k,k))
    assert len(keys)==198
    (HERE/'paths.txt').write_text('\n'.join(str(p) for p in sorted(w.paths))+'\n')
    out=CACHE/'rows';out.mkdir(exist_ok=True)
    for i,k in enumerate(keys):
        record=out/(k+'.json'); factors=out/(k+'.pt')
        if not (record.exists() and factors.exists()):
            row,f=matrix(k,w)
            torch.save(f,factors)
            tmp=record.with_suffix('.tmp')
            tmp.write_text(json.dumps(row,allow_nan=False));tmp.replace(record)
        if i%10==0:print(i,k,flush=True)


if __name__=='__main__':
    main()
