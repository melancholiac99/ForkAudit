"""Finite linear-head replay. All rows of the vocabulary participate in normalization."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from prepare import BASE, DELAY, HEAD, HERE, ROOT, WORK, json, snapshots
from exact import matched_scores
from measure import objective
sys.path.insert(0, str(HERE.parents[1]))
from objective import basis_rows, events, moments, reconstruct, uniform_head

SCALES=(.5,1.,2.)
ARMS=('graft','adam','full','diag','cap3','match_full','match_diag','match_cap3')

def gram(matrix):
    out=torch.zeros(matrix.shape[1],matrix.shape[1],dtype=torch.float64)
    for block in matrix.split(4096):
        b=block.double()
        out.addmm_(b.T,b)
    return out

def metrics(spectrum, energy, ridge):
    b=spectrum+ridge
    numerator=(energy*b).sum()
    denominator=(energy/b).sum()
    multiplier=(numerator/denominator).sqrt()
    factor=multiplier/b
    ratio=((energy*factor.square()).sum()/energy.sum()).sqrt().item()
    response=(energy*factor.square()*b).sum()/numerator
    assert abs(response.item()-1)<1e-7
    return factor,dict(length_ratio=ratio, response_ratio=response.item(),condition=(b.max()/b.min()).item(),
                       projection_ratio=(energy*factor).sum().item()/energy.sum().item(),ridge=float(ridge))

def spectral_energy(matrix,basis):
    return (basis*(matrix@basis)).sum(0).clamp_min(0)

@torch.inference_mode()
def run(step):
    torch.set_num_threads(8)
    start=time.monotonic()
    data=torch.load(WORK/str(step)/'features.pt',map_location='cpu')
    sh,th=data['student'],data['teacher']
    sn=snapshots(step,'cpu')
    weight=sn[1 if step==1 else 0].get_parameter(HEAD)
    with safe_open(str(BASE.parent/'teacher/model.safetensors'),framework='pt') as f:
        tw=f.get_tensor(HEAD).float()
    meta=json.loads((ROOT/f'formal/snapshots/{step}/0.json').read_text())
    b1,b2=meta['betas']
    m,v=[s.get_parameter(HEAD) for s in sn[3:]]
    t=step
    if step==25:
        clip=json.loads((HERE.parent/'delayed_feedback/selection.json').read_text())['clip_factors'][2]
        g=torch.load(DELAY/'B'/f'{HEAD}.pt',map_location='cpu').mul_(-clip)
        m=m.lerp(g,1-b1)
        v=v.mul(b2).addcmul_(g,g,value=1-b2)
        t+=1
        del g
    adam=m/(v.sqrt().div_((1-b2**t)**.5).add_(meta['eps']))
    radius=meta['lr']*adam.norm(dtype=torch.float64).item()/(1-b1**t)
    adam.mul_(-radius/adam.norm(dtype=torch.float64).item())
    graft=m.mul(-radius/m.norm(dtype=torch.float64).item())
    C=gram(sh[:4096])/4096
    eig,basis=torch.linalg.eigh(C)
    assert eig.min()>-1e-8
    eig=eig.clamp_min(0)
    ggram=gram(graft)
    trace=C.diag().mean().clamp_min(1e-12)
    cap=max(float(trace),float((eig[-1]-3*eig[0])/2))
    rules={}
    stats={}
    for name,w,B,energy,l in [('full',eig,basis,spectral_energy(ggram,basis),trace),
                               ('cap3',eig,basis,spectral_energy(ggram,basis),cap),
                               ('diag',C.diag(),None,ggram.diag(),trace)]:
        factor,stats[name]=metrics(w,energy,l)
        rules[name]=(B*factor)@B.T if B is not None else torch.diag(factor)
    assert stats['cap3']['length_ratio']<=3**.5+1e-7
    table=torch.load('/mnt/data3/ForkAudit/teacher-shift-subspace/audit_Gaussian_11.pt',map_location='cpu')
    A=torch.zeros_like(graft)
    E=torch.zeros_like(graft)
    max_residual=0.
    for x,y in zip(sh[:4096].split(64),th[:4096].split(64)):
        z=x@weight.T
        ids=z.topk(16).indices
        lp=events(z,ids)
        lq=events(y@tw.T,ids)
        w=lp[:,:16].softmax(-1)
        rows=basis_rows(table,ids,8)
        fit,residual,_=reconstruct(uniform_head(lp),rows,moments(rows,lq))
        max_residual=max(max_residual,residual.max().item())
        probs=z.softmax(-1)
        for dest,adv in ((A,w*(lq[:,:16]-lp[:,:16])),(E,w*(fit[:,:16]-lq[:,:16]))):
            dz=probs*(-adv.sum(1).float()[:,None])
            dz.scatter_add_(1,ids,adv.float())
            dest.addmm_(dz.T,x,alpha=1/4096)
    assert max_residual<1e-7
    raw_a,raw_e=gram(A),gram(E)
    del A,E
    rawratio=(raw_e.trace()/raw_a.trace()).sqrt().item()
    for name,transform in rules.items():
        sq=transform@transform.T
        d=((raw_e*sq).sum()/(raw_a*sq).sum()).sqrt().item()/rawratio
        assert d<=stats[name]['condition']*(1+1e-7)
        stats[name]['relative_error_amplification']=d
    print(step,'geometry ready',stats,flush=True)
    scores={arm:{str(s):[] for s in SCALES} for arm in ARMS}
    pos=4096
    for n in data['lengths']:
        x=sh[pos:pos+n]; y=th[pos:pos+n]; pos+=n
        lp=(x@weight.T).double().log_softmax(-1)
        pr=lp.exp()
        p,ix=lp.topk(16)
        q=(y@tw.T).double().log_softmax(-1).gather(1,ix)
        adv=p.softmax(1)*(q-p)
        base_shift=(x@graft.T).double()
        for arm in ARMS:
            if arm=='graft': shift=base_shift
            elif arm=='adam':shift=(x@adam.T).double()
            elif arm.startswith('match_'):shift=base_shift*stats[arm[6:]]['length_ratio']
            else:shift=((x.double()@rules[arm]).float()@graft.T).double()
            for s in SCALES:
                d=s*shift
                norm=(lp+d).logsumexp(-1)
                log_ratio=d.gather(1,ix)-norm[:,None]
                gain=(objective(log_ratio,adv)-adv).sum(1).mean().item()
                kl=(norm-(pr*d).sum(1)).mean().item()
                assert np.isfinite(gain) and kl>=-1e-13
                scores[arm][str(s)].append([gain,kl])
    # Validate the panel mean at the same KL using an actual finite-step score.
    # Work one direction at a time so the full vocabulary fits CPU memory.
    exact={}
    target=float(np.mean(np.array(scores['graft']['1.0'])[:,1]))
    for arm in ('full','diag','cap3','adam'):
        grid=np.array([scores[arm][str(s)] for s in SCALES]).mean(1)[:,1]
        if not (grid[0]<=target<=grid[-1]):
            exact[arm]=None
            continue
        initial=float(np.interp(np.sqrt(target),np.sqrt(grid),SCALES))
        cache=[]
        pos=4096
        for n in data['lengths']:
            x,y=sh[pos:pos+n],th[pos:pos+n]
            pos+=n
            lp=(x@weight.T).double().log_softmax(-1)
            p,ix=lp.topk(16)
            teacher=(y@tw.T).double().log_softmax(-1).gather(1,ix)
            delta=(x@adam.T if arm=='adam' else (x.double()@rules[arm]).float()@graft.T)
            cache.append((lp,delta,ix,p.softmax(1)*(teacher-p)))
        exact[arm]=matched_scores(cache,target,initial,objective)
        del cache
    result=dict(exact_at_graft_kl=exact,step=t,donors=data['chosen'],qids=data['qids'],radius=radius,stats=stats,
                raw_sample_relative_error=rawratio,fit_max_moment_error=max_residual,
                gram=dict(min=eig[0].item(),max=eig[-1].item(),trace_mean=trace.item()),
                scores=scores,seconds=time.monotonic()-start)
    out=HERE/f'step{t}.json'
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(out)

if __name__=='__main__':run(int(sys.argv[1]))
