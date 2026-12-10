"""Apply moment-only budgets on the five archived native updates."""
import json
import sys
import numpy as np
import torch
from prepare import BASE,HERE,dump,inputs,load_net,reset,snapshots
from measure import ROOT,logp,objective
from gen2_geometry import dot,length,transfers


@torch.inference_mode()
def run(step):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    ss=snapshots(step,'cuda')
    meta=json.loads((ROOT/f'formal/snapshots/{step}/0.json').read_text())
    net=load_net(BASE,'cuda')
    reset(net,ss[1])
    data=inputs()+torch.load(BASE.parents[1]/'conditional-feedback/diagnostic.pt')
    teacher=load_net(BASE.parent/'teacher','cuda')
    panel=[]
    for row in data:
        p,ix=logp(net,row).topk(16)
        q=logp(teacher,row).gather(1,ix)
        panel.append((p,ix,p.double().softmax(1)*(q-p).double()))
    del teacher
    stats,origin,direction,prior={},{},{},{}
    b1,b2=meta['betas']
    for n,p in net.named_parameters():
        m=ss[3].get_parameter(n).cuda()
        a=m/(ss[4].get_parameter(n).cuda().sqrt()/(1-b2**step)**.5+meta['eps'])
        mn,an=length(m),length(a)
        r=meta['lr']*an/(1-b1**step)
        stats[n]=dict(r=r,shape=list(p.shape),mass=mn/r if r else 0.,
                      alignment=dot(m,a)/(mn*an) if mn and an else 0.)
        prior[n]=ss[1].get_parameter(n).cuda()
        origin[n]=prior[n]*(1-meta['lr']*meta['wd'])
        direction[n]=m*(-r/mn) if mn else torch.zeros_like(m)
    arms={}
    for arm in ('graft','mass_plus','mass_minus','alignment_plus','alignment_minus'):
        factor={n:1. for n in stats}
        if arm!='graft':
            score,sign=arm.split('_')
            factor=transfers(stats,score,1 if sign=='plus' else -1)
        motion=0.
        for n,p in net.named_parameters():
            torch.add(origin[n],direction[n],alpha=factor[n],out=p)
            motion+=length(p-prior[n])**2
        gains=[]
        for row,(p0,ix,adv) in zip(data,panel):
            shift=(logp(net,row).gather(1,ix)-p0).double()
            gains.append((objective(shift,adv)-adv).sum(1).mean().item())
        arms[arm]=dict(gains=gains,motion=motion**.5)
    prior=json.loads((HERE.parent/f'fusion/step{step}.json').read_text())['arms']['0.0']['finite']
    diagnostic=json.loads((ROOT/f'probe-{step}.json').read_text())['adam_graft']
    np.testing.assert_allclose(arms['graft']['gains'],list(prior)+[v[1] for v in diagnostic],atol=2e-6,rtol=2e-4)
    dump(HERE/f'native{step}.json',dict(arms=arms,qids=[str(r['qid']) for r in data],stats=stats))
    print('verified native',step,flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
