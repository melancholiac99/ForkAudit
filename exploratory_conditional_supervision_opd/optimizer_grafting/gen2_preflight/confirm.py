"""Single prospective test on newly reserved DAPO questions at the earlier checkpoint."""
import json
import numpy as np
import torch
from gen2_geometry import dot,length,transfers
from prepare import BASE,HERE,STORE,dump,load_net,reset,snapshots
from measure import ROOT,logp,objective


@torch.inference_mode()
def confirm():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    step=5
    ss=snapshots(step,'cuda')
    meta=json.loads((ROOT/f'formal/snapshots/{step}/0.json').read_text())
    model=load_net(BASE,'cuda')
    reset(model,ss[0])
    data=json.loads((HERE/'fresh-panel.json').read_text())
    donors=json.loads((HERE/'donors5.json').read_text())
    assert len(data)==32 and len(donors)==64
    assert len({str(r['qid']) for r in donors+data})==96
    assert len({tuple(r['prompt']) for r in donors+data})==96
    data=[dict(r,answer=torch.tensor(r['answer'])) for r in data]
    teacher=load_net(BASE.parent/'teacher','cuda')
    panel=[]
    for row in data:
        p,ix=logp(model,row).topk(16)
        tq=logp(teacher,row).gather(1,ix)
        panel.append((p,ix,p.double().softmax(1)*(tq-p).double()))
    del teacher
    stats,origin,history,adaptive={},{},{},{}
    b1,b2=meta['betas']
    receipt=json.loads((STORE/'5/receipt.json').read_text())
    clip=min(1.,1./(receipt['norm']+1e-6))
    for n,p in model.named_parameters():
        g=torch.load(STORE/'5'/f'{n}.pt',map_location='cuda').mul_(-clip)
        old=ss[3].get_parameter(n).cuda()
        m=old.lerp(g,1-b1)
        v=ss[4].get_parameter(n).cuda().mul_(b2).addcmul_(g,g,value=1-b2)
        a=m/(v.sqrt()/(1-b2**6)**.5+meta['eps'])
        an,mn,gn,on=map(length,(a,m,g,old))
        r=meta['lr']*an/(1-b1**6)
        stats[n]=dict(r=r,shape=list(p.shape),time=dot(g,old)/(gn*on) if gn and on else 0.)
        history[n]=m*(-r/mn) if mn else torch.zeros_like(m)
        adaptive[n]=a*(-r/an) if an else torch.zeros_like(a)
        origin[n]=ss[0].get_parameter(n).cuda()*(1-meta['lr']*meta['wd'])
    arms={}
    for arm in ['graft','adam','fixed','forward','reverse']:
        f=transfers(stats,'time',{'forward':1,'reverse':-1}.get(arm,0))
        for n,p in model.named_parameters():
            if arm=='graft':
                u=history[n]
            elif arm=='adam':
                u=adaptive[n]
            else:
                u=history[n]*.75+adaptive[n]*.25
                un=length(u)
                if un:u*=stats[n]['r']/un
            torch.add(origin[n],u,alpha=f[n],out=p)
        gains=[]
        for row,(p0,ix,adv) in zip(data,panel):
            shift=(logp(model,row).gather(1,ix)-p0).double()
            gains.append((objective(shift,adv)-adv).sum(1).mean().item())
        arms[arm]=gains
    draws=np.random.default_rng(42).integers(32,size=(10000,32))
    contrasts={}
    for baseline in ['fixed','graft','reverse']:
        d=np.subtract(arms['forward'],arms[baseline])
        contrasts[baseline]=[d.mean(),*np.quantile(d[draws].mean(1),[.025,.975])]
    dump(HERE/'confirmation.json',dict(parent=step,step=step+1,source=receipt,qids=[r['qid'] for r in data],
         arms=arms,contrasts=contrasts,passed=bool(all(contrasts[k][1]>0 for k in ('fixed','graft')))))
if __name__=='__main__':confirm()
