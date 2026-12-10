"""Replay the fixed-fusion × temporal-budget factorial cells without a gradient pass."""
import sys
import json
import numpy as np
import torch
from gen2_geometry import length,transfers
from prepare import BASE,HERE,STORE,dump,inputs,load_net,reset,rows,snapshots,CACHE
from measure import ROOT,logp,objective


@torch.inference_mode()
def main(tag):
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(1)
    record=json.loads((HERE/f'finite-{tag}.json').read_text())
    parent=record['parent']
    meta=json.loads((ROOT/f'formal/snapshots/{parent}/0.json').read_text())
    b1,b2=meta['betas']
    ss=snapshots(parent,'cuda')
    net=load_net(BASE,'cuda')
    reset(net,ss[0])
    data=inputs()+torch.load(BASE.parents[1]/'conditional-feedback/diagnostic.pt')
    if tag=='long':
        data += [dict(r,answer=torch.tensor(r['answer'])) for r in rows('cal')]
    assert record['qids']==[str(r['qid']) for r in data]
    teacher=load_net(BASE.parent/'teacher','cuda')
    panel=[]
    for row in data:
        p,ix=logp(net,row).topk(16)
        q=logp(teacher,row).gather(1,ix)
        panel.append((p,ix,p.double().softmax(1)*(q-p).double()))
    del teacher
    stats=json.loads((HERE/f'geometry-{tag}.json').read_text())
    origin,direction={},{}
    for n,p in net.named_parameters():
        folder=CACHE/'B' if tag=='long' else STORE/tag
        g=torch.load(folder/f'{n}.pt',map_location='cuda').mul_(-record['clip'])
        m=ss[3].get_parameter(n).cuda().lerp(g,1-b1)
        var=ss[4].get_parameter(n).cuda().mul_(b2).addcmul_(g,g,value=1-b2)
        a=m/(var.sqrt()/(1-b2**(parent+1))**.5+meta['eps'])
        r=stats[n]['r']
        if r:
            u=m*(-.75/length(m))+a*(-.25/length(a))
            u*=r/length(u)
        else:u=torch.zeros_like(m)
        direction[n]=u
        origin[n]=ss[0].get_parameter(n).cuda()*(1-meta['lr']*meta['wd'])
    out={}
    for name,sign in [('fixed',0),('fixed_time_plus',1),('fixed_time_minus',-1)]:
        factor=transfers(stats,'time',sign)
        for n,p in net.named_parameters():
            torch.add(origin[n],direction[n],alpha=factor[n],out=p)
        gains=[]
        for row,(p0,ix,adv) in zip(data,panel):
            shift=(logp(net,row).gather(1,ix)-p0).double()
            gains.append((objective(shift,adv)-adv).sum(1).mean().item())
        out[name]=gains
    np.testing.assert_allclose(out['fixed'],record['arms']['fixed']['gains'],atol=2e-6,rtol=2e-4)
    dump(HERE/f'factor-{tag}.json',dict(qids=record['qids'],arms=out))
if __name__=='__main__':main(sys.argv[1])
