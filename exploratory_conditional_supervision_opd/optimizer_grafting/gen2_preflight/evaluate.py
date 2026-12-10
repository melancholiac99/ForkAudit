"""Evaluate matched finite parameter forks from the same optimizer history."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from gen2_geometry import dot, innovation, length, transfers
from prepare import BASE,CACHE,HERE,STORE,dump,inputs,load_net,reset,rows,snapshots
from measure import ROOT,logp,objective

METHODS=('graft','adam','fixed','innovation','tempered','time_plus','time_minus','mass_plus','mass_minus',
         'alignment_plus','alignment_minus','combined')


@torch.inference_mode()
def evaluate(tag):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    long=tag=='long'
    parent=25 if long else int(tag)
    step=parent+1
    folder=CACHE/'B' if long else STORE/tag
    meta=json.loads((ROOT/f'formal/snapshots/{parent}/0.json').read_text())
    if long:
        clip=json.loads((HERE.parent/'delayed_feedback/selection.json').read_text())['clip_factors'][2]
    else:
        gradnorm=json.loads((folder/'receipt.json').read_text())['norm']
        clip=min(1.,1./(gradnorm+1e-6))
    hist=snapshots(parent,'cuda')
    net=load_net(BASE,'cuda')
    reset(net,hist[0])
    data=inputs()+torch.load(BASE.parents[1]/'conditional-feedback/diagnostic.pt')
    if long:
        data+= [dict(r,answer=torch.tensor(r['answer'])) for r in rows('cal')]
    teacher=load_net(BASE.parent/'teacher','cuda')
    panel=[]
    for row in data:
        p,ix=logp(net,row).topk(16)
        q=logp(teacher,row).gather(1,ix)
        panel.append((p,ix,p.double().softmax(1)*(q-p).double()))
    del teacher
    stats={}
    b1,b2=meta['betas']
    scratch=STORE/f'dirs-{tag}'
    scratch.mkdir(exist_ok=True,parents=True)
    def file(key,n):return scratch/f'{key}-{n}.bin'
    for n,p in net.named_parameters():
        old=hist[3].get_parameter(n).cuda()
        g=torch.load(folder/f'{n}.pt',map_location='cuda').mul_(-clip)
        m=old.lerp(g,1-b1)
        den=hist[4].get_parameter(n).cuda().mul_(b2).addcmul_(g,g,value=1-b2)
        den.sqrt_().div_((1-b2**step)**.5).add_(meta['eps'])
        a=m/den
        an,mn,on,gn=map(length,(a,m,old,g))
        r=meta['lr']*an/(1-b1**step)
        fresh,mid,fraction=innovation(m,old,den)
        stats[n]=dict(r=r,shape=list(p.shape),mass=mn/r if r else 0.,alignment=dot(m,a)/(mn*an) if mn and an else 0.,
                      time=dot(g,old)/(gn*on) if gn and on else 0.,innovation_fraction=fraction)
        for key,x in [('graft',m),('adam',a),('innovation',fresh),('tempered',mid)]:
            norm=length(x)
            if key in ('innovation','tempered') and mn:
                assert abs(norm/mn-1)<3e-6
            (x*(-r/norm) if norm else torch.zeros_like(x)).cpu().numpy().tofile(file(key,n))
    del old,g,m,den,a,fresh,mid,x
    dump(HERE/f'geometry-{tag}.json',stats)
    # Keep repeatedly used tensors resident for all twelve counterfactuals.
    # The native prior and the Graft vector require two additional model copies.
    torch.cuda.empty_cache()
    prior_bank={n:hist[0].get_parameter(n).cuda() for n,_ in net.named_parameters()}
    graft_bank={n:torch.from_file(str(file('graft',n)),size=p.numel()).reshape(p.shape).cuda()
                for n,p in net.named_parameters()}
    arms={}
    rr=sum(s['r']**2 for s in stats.values())
    for arm in METHODS:
        mult={n:1. for n in stats}
        key=arm
        if arm=='combined' or '_' in arm:
            score,pol=('mass','plus') if arm=='combined' else arm.split('_')
            mult=transfers(stats,score,1 if pol=='plus' else -1)
            key='tempered' if arm=='combined' else 'graft'
        assert abs(sum((mult[n]*s['r'])**2 for n,s in stats.items())/rr-1)<1e-10
        actual=adaptive=0.
        for n,p in net.named_parameters():
            def read(kind):
                if kind=='graft':
                    return graft_bank[n]
                return torch.from_file(str(file(kind,n)),size=p.numel()).reshape(p.shape).cuda()
            if key=='fixed':
                u=read('graft')*.75+read('adam')*.25
                un=length(u)
                if un:u*=stats[n]['r']/un
            else:
                u=read(key)
            prior=prior_bank[n]
            p.copy_(prior*(1-meta['lr']*meta['wd']))
            p.add_(u,alpha=mult[n])
            adaptive+=(length(u)*mult[n])**2
            actual+=length(p-prior)**2
        assert abs(adaptive/rr-1)<3e-6
        gains=[]
        for row,(p0,ix,adv) in zip(data,panel):
            shift=(logp(net,row).gather(1,ix)-p0).double()
            gains.append((objective(shift,adv)-adv).sum(1).mean().item())
        arms[arm]=dict(gains=gains,motion=actual**.5,adaptive=adaptive**.5)
        dump(STORE/f'progress-{tag}.json',arms)
        print(tag,arm,np.mean(gains[:32]),flush=True)
    if long:
        ref=json.loads((HERE.parent/'delayed_feedback/receipts.json').read_text())['arms']
        for arm in ('graft','fixed'):
            np.testing.assert_allclose(arms[arm]['gains'][-16:],ref[arm]['finite'],atol=1e-6,rtol=1e-4)
    dump(HERE/f'finite-{tag}.json',dict(parent=parent,step=step,clip=clip,qids=[str(r['qid']) for r in data],arms=arms))
    for n in stats:
        for k in ('graft','adam','innovation','tempered'):
            file(k,n).unlink()
    scratch.rmdir()

if __name__=='__main__':evaluate(sys.argv[1])
