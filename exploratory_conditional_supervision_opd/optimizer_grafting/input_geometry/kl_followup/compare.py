"""Direct finite changes at matched mean student KL, using one CPU process."""
import json
import time
import torch
import numpy as np
from safetensors import safe_open
from features import HERE,BASE,WORK,snapshots,panels
from head_response import HEAD, ROOT, DELAY, gram, spectral_energy, metrics, objective

def directions(step,donor):
    ss=snapshots(step,'cpu')
    w=ss[1 if step==1 else 0].get_parameter(HEAD)
    m=ss[3].get_parameter(HEAD)
    if step==25:
        clip=json.loads((HERE.parents[1]/'delayed_feedback/selection.json').read_text())['clip_factors'][2]
        meta=json.loads((ROOT/'formal/snapshots/25/0.json').read_text())
        g=torch.load(DELAY/'B'/f'{HEAD}.pt',map_location='cpu')
        m=m.lerp(-clip*g,1-meta['betas'][0])
    prior=json.loads((HERE.parent/f'step{1 if step==1 else 26}.json').read_text())
    graft=m.mul(-prior['radius']/m.norm(dtype=torch.float64).item())
    c=gram(donor)/len(donor)
    eig,b=torch.linalg.eigh(c)
    eig=eig.clamp_min(0)
    energy=gram(graft)
    e=spectral_energy(energy,b)
    lam=c.diag().mean()
    cap=max(float(lam),float((eig[-1]-3*eig[0])/2))
    transforms={}
    radii={'graft':1.}
    for name,values,amounts,ridge in [('full',eig,e,lam),('diag',c.diag(),energy.diag(),lam),('cap3',eig,e,cap)]:
        factors,st=metrics(values,amounts,ridge)
        transforms[name]=torch.diag(factors) if name=='diag' else (b*factors)@b.T
        radii[name]=st['length_ratio']
        assert abs(radii[name]-prior['stats'][name]['length_ratio'])<1e-5
    share=float(e[-1]/energy.trace())
    v=b[:,-1]
    length=(1-(8/9)*share)**.5
    transforms['rank1']=(torch.eye(len(v),dtype=v.dtype)-(2/3)*torch.outer(v,v))/length
    radii['rank1']=1.
    top_factors=1/(eig+cap)
    rank_factors=torch.ones_like(eig)
    rank_factors[-1]=1/3
    cosine=(e*top_factors*rank_factors).sum()/((e*top_factors.square()).sum()*(e*rank_factors.square()).sum()).sqrt()
    return w,graft,transforms,radii,dict(top_gram_share=float(eig[-1]/eig.sum()),top_momentum_share=share,rank_cap_cosine=float(cosine))

def readout(rows,k):
    out=[]
    for logp,delta,idx_delta,adv in rows:
        z=logp+k*delta
        lse=z.logsumexp(1)
        deriv=((z-lse[:,None]).exp()*delta).sum(1)
        shift=k*idx_delta-lse[:,None]
        dshift=idx_delta-deriv[:,None]
        gain=(objective(shift,adv)-adv).sum(1).mean()
        # Only the 16 fixed candidates are needed for the objective derivative.
        eps=1.e-5
        dg=((objective(shift+eps*dshift,adv)-objective(shift-eps*dshift,adv))/(2*eps)).sum(1).mean()
        out.append([gain.item(),lse.mean().item(),dg.item(),deriv.mean().item()])
    return np.asarray(out)

def solve(rows,target,start):
    scale=start
    for _ in range(16):
        out=readout(rows,scale)
        kl=out[:,1].mean()
        if abs(kl-target)<=max(1e-13,1e-6*target):return scale,out
        slope=out[:,3].mean()
        assert slope>0
        scale=float(np.clip(scale-(kl-target)/slope,scale*.25,scale*2))
    raise RuntimeError('exact full-vocabulary KL match failed')

@torch.inference_mode()
def run(step):
    begin=time.monotonic()
    original,extra=panels(step)
    w,g,trans,radii,stats=directions(step,original['student'][:4096])
    with safe_open(str(BASE.parent/'teacher/model.safetensors'),framework='pt') as f:
        tw=f.get_tensor(HEAD).float()
    output={}
    discovery_scales={}
    for label,bank in [('original',original),('independent',extra)]:
        pos=4096 if label=='original' else 0
        panel=[]
        for n in bank['lengths']:
            x,y=bank['student'][pos:pos+n],bank['teacher'][pos:pos+n]
            pos+=n
            lp=(x@w.T).double().log_softmax(1)
            p,ix=lp.topk(16)
            q=(y@tw.T).double().log_softmax(1).gather(1,ix)
            panel.append((x,lp,ix,p.softmax(1)*(q-p)))
        arms={}
        target=None
        for arm in ('graft','cap3','rank1','full','diag'):
            rows=[]
            for x,lp,ix,adv in panel:
                h=(x.double()@trans[arm]).float() if arm!='graft' else x
                d=(h@g.T).double()
                d-=(lp.exp()*d).sum(1,keepdim=True)
                rows.append((lp,d,d.gather(1,ix),adv))
            start=discovery_scales.get(arm,1.)
            frozen=readout(rows,start)
            if arm=='graft':
                scale,measured=1.,frozen
                target=measured[:,1].mean()
            else:
                scale,measured=solve(rows,target,start*np.sqrt(target/frozen[:,1].mean()))
            if label=='original':discovery_scales[arm]=scale
            arms[arm]=dict(scale=scale,parameter_length_ratio=scale*radii[arm],observations=measured.tolist())
            if label=='independent':arms[arm]['original_scale_observations']=frozen.tolist()
            if label=='original' and arm in ('graft','cap3'):
                raw=json.loads((HERE.parent/f'step{1 if step==1 else 26}.json').read_text())
                ref=raw['scores']['graft']['1.0'] if arm=='graft' else raw['exact_at_graft_kl']['cap3']['gain_kl']
                np.testing.assert_allclose(measured[:,:2],ref,atol=2e-8,rtol=1e-4)
            del rows
            print(step,label,arm,float(scale),float(measured[:,0].mean()),flush=True)
        output[label]=dict(qids=bank['qids'],arms=arms,target=float(target))
        del panel
    dest=HERE/f'comparison{1 if step==1 else 26}.json'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(step=step,geometry=stats,panels=output,seconds=time.monotonic()-begin),indent=2,allow_nan=False)+'\n')
    tmp.replace(dest)

if __name__=='__main__':
    torch.set_num_threads(8)
    for step in (1,25):
        if not (HERE/f'comparison{1 if step==1 else 26}.json').exists():run(step)
