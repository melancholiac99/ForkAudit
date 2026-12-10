"""Factor sorted within-row magnitudes and feature rankings while holding row norms."""
import sys
import json
import numpy as np
import torch
from run import BASE, CACHE, HEAD, HERE, ROOT, SELECTION, directions, dump, hidden, length, load_net, objective, read_grad, reset, rownorm, rows, snapshots
from measure import inputs, current_rows, logp


def hybrid(graft,adam,shape,order,perm,rng):
    vals=graft if shape=='G' else adam
    source=graft if order=='G' else adam
    if shape==order:
        return vals
    sort_vals=vals[:,perm].abs().sort(1).values
    keys=source[:,perm].abs()
    if order=='random':
        keys=torch.rand(keys.shape,device=keys.device,generator=rng).masked_fill_(keys==0,-1)
    order_ix=keys.argsort(dim=1,stable=True)
    dest=perm[order_ix]
    out=torch.empty_like(vals)
    out.scatter_(1,dest,sort_vals)
    out*=graft.sign()
    torch.testing.assert_close(rownorm(out),rownorm(graft),rtol=2e-6,atol=1e-15)
    assert torch.equal(out.sign(),graft.sign())
    return out


@torch.inference_mode()
def main(step):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    hist=1 if step==1 else 25
    ss=snapshots(hist,'cuda')
    model=load_net(BASE,'cuda')
    meta=json.loads((ROOT/f'formal/snapshots/{hist}/0.json').read_text())
    b1,b2=meta['betas']
    m=ss[3].get_parameter(HEAD).cuda()
    v=ss[4].get_parameter(HEAD).cuda()
    if step in (1,25):
        prior=ss[1]
        reset(model,prior)
        data=current_rows(model,inputs(),step)
        teacher=load_net(BASE.parent/'teacher','cuda')
        features=[]
        for row in data:
            p,ix=logp(model,row).topk(16)
            q=logp(teacher,row).gather(1,ix)
            features.append((p,ix,p.double().softmax(1)*(q-p).double()))
        del teacher
        reset(model,ss[0])
        data=[dict(row,answer=row['answer'].tolist()) for row in data]
    else:
        prior=ss[0]
        data=rows('cal')
        features=[tuple(a.cuda() for a in torch.load(CACHE/f'features-{i}.pt')) for i in range(64,96)]
        clip=json.loads(SELECTION.read_text())['clip_factors'][2]
        grad=-clip*read_grad('B',HEAD)
        m=m.lerp(grad,1-b1)
        v=v.mul(b2).addcmul_(grad,grad,value=1-b2)
        for n,p in model.named_parameters():
            grad=-clip*read_grad('B',n)
            moment=ss[3].get_parameter(n).cuda().lerp(grad,1-b1)
            var=ss[4].get_parameter(n).cuda().mul(b2).addcmul_(grad,grad,value=1-b2)
            dg,_,r=directions(moment,var,step,meta)
            p.copy_(prior.get_parameter(n).cuda()*(1-meta['lr']*meta['wd']))
            if r:
                p.add_(dg,alpha=r/length(dg))
    head=model.lm_head.weight
    origin=prior.get_parameter(HEAD).cuda()*(1-meta['lr']*meta['wd'])
    dg,da,r=directions(m,v,step,meta)
    g=dg*r
    a=da*r
    an=rownorm(a)
    a*= (rownorm(g)/an.masked_fill(an==0,1)).float()[:,None]
    assert torch.equal(g.sign(),a.sign())
    hs=[hidden(model,row) for row in data]
    tie=torch.randperm(head.shape[1],device='cuda',generator=torch.Generator(device='cuda').manual_seed(42))
    rng=torch.Generator(device='cuda').manual_seed(20261212)
    gains={}
    for shape,order in [('A','A'),('A','G'),('G','A'),('G','G'),('G','random')]:
        for start in range(0,len(g),512):
            sl=slice(start,start+512)
            direction=hybrid(g[sl],a[sl],shape,order,tie,rng)
            torch.add(origin[sl],direction,out=head[sl])
        scores=[]
        for h,(p,ix,adv) in zip(hs,features):
            shift=(model.lm_head(h).log_softmax(-1).gather(1,ix)-p).double()
            scores.append((objective(shift,adv)-adv).sum(1).mean().item())
        gains[shape+'_'+order]=scores
        print(step,shape,order,np.mean(scores),flush=True)
    if step==25:
        archived=json.loads((HERE.parent/'head_structure/finite25.json').read_text())
        ref=dict(qids=archived['qids'],arms={k:dict(gains=v) for k,v in archived['arms'].items()})
    else:
        ref=json.loads((HERE/('finite1.json' if step==1 else 'finite.json')).read_text())
    for key,arm in [('G_G','graft'),('A_A','row')]:
        np.testing.assert_allclose(gains[key],ref['arms'][arm]['gains'],rtol=2e-4,atol=1e-6)
    dump(HERE/f'within{step}.json',dict(qids=ref['qids'],arms=gains))


if __name__=='__main__':
    main(int(sys.argv[1]))
