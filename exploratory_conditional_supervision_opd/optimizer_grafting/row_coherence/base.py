"""Apply the fixed row budget diagnostic at Base using the historical score archive."""
import hashlib
import json
from pathlib import Path

from dose import budgets

import numpy as np
import torch
from run import BASE, HEAD, HERE, ROOT, dump, load_net, match, objective, reset, rownorm, snapshots
from measure import current_rows, inputs, logp

SOURCE=Path('/mnt/data4/ForkAudit/sparse-preference-v1/frozen/base')


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    b=torch.load(SOURCE/'batch.pt')
    ids,lp,lq=torch.load(SOURCE/'diagnostic_input.pt')
    valid=b['response_mask'].bool()
    assert torch.equal(b['student_top_k_ids'][valid].long(),ids)
    ref=json.loads((HERE.parents[1]/'functional_only/student_spectrum/ca_inputs.json').read_text())['frozen_batch']
    for key in ('input_ids','response_mask','student_top_k_ids'):
        assert hashlib.sha256(b[key].contiguous().numpy().tobytes()).hexdigest()==ref[key]
    ss=snapshots(1,'cuda')
    model=load_net(BASE,'cuda')
    reset(model,ss[1])
    rows=current_rows(model,inputs(),1)
    teacher=load_net(BASE.parent/'teacher','cuda')
    panel=[]
    for row in rows:
        p,ind=logp(model,row).topk(16)
        q=logp(teacher,row).gather(1,ind)
        panel.append((p,ind,p.double().softmax(1)*(q-p).double()))
    del teacher
    head=model.lm_head.weight
    counts=torch.zeros(head.shape[0],dtype=torch.long)
    covers=torch.zeros((2,len(counts)),dtype=torch.long)
    offsets=np.r_[0,np.cumsum(valid.sum(1).numpy())]
    for i in range(64):
        n=torch.bincount(ids[offsets[i]:offsets[i+1]].flatten(),minlength=len(counts))
        counts+=n
        covers[i//32]+=n.gt(0)
    eligible=((covers.sum(0)>=4)&(covers.min(0).values>0)).nonzero().flatten().cuda()
    key=torch.full((len(counts),),-1,device='cuda')
    key[eligible]=torch.arange(len(eligible),device='cuda')
    sums=torch.zeros((2,len(eligible),head.shape[1]),device='cuda')
    energy=torch.zeros(len(eligible),device='cuda',dtype=torch.float64)
    for i in range(64):
        att=b['attention_mask'][i].bool()
        tok=b['input_ids'][i,att].long().cuda()
        depth=(att.cumsum(0)[-len(valid[i]):][valid[i]]-2).long().cuda()
        h=model.model(tok[None],use_cache=False).last_hidden_state[0,depth]
        gradient=torch.zeros_like(sums[0])
        for start in range(0,len(h),64):
            x=h[start:start+64]
            sl=slice(offsets[i]+start,offsets[i]+start+len(x))
            adv=(lp[sl,:16].softmax(1)*(lq[sl,:16]-lp[sl,:16])).cuda()
            full=model.lm_head(x).softmax(-1)
            delta=-full[:,eligible]*adv.sum(1)[:,None]
            loc=key[ids[sl].cuda()]
            t,j=(loc>=0).nonzero(as_tuple=True)
            delta[t,loc[t,j]]+=adv[t,j]
            gradient.addmm_(delta.T.contiguous(),x,alpha=1/int(offsets[-1]))
        sums[i//32]+=gradient
        energy+=rownorm(gradient).square()
    meta=json.loads((ROOT/'formal/snapshots/1/0.json').read_text())
    b1,b2=meta['betas']
    m=-ss[3].get_parameter(HEAD).cuda()
    current=sums.sum(0)
    actual=m[eligible]
    cross=(actual.double()*current).sum()
    cosine=float(cross/(actual.norm(dtype=torch.float64)*current.norm(dtype=torch.float64)))
    scale=float(cross/current.norm(dtype=torch.float64).square())
    err=float((actual-scale*current).norm(dtype=torch.float64)/actual.norm(dtype=torch.float64))
    dump(HERE/'checks1.json',dict(positions=int(offsets[-1]),source_native_cosine=cosine,
                                 least_squares_scale=scale,relative_error=err))
    adam=m/(1-b1)/(ss[4].get_parameter(HEAD).cuda().sqrt()/(1-b2)**.5+meta['eps'])*meta['lr']
    size=rownorm(m)*(adam.norm(dtype=torch.float64)/m.norm(dtype=torch.float64))
    asize=rownorm(adam)
    co=(sums[0].double()*sums[1]).sum(1)/(rownorm(sums[0])*rownorm(sums[1])).clamp_min(1e-40)
    np.savez_compressed(HERE/'rows1.npz',ids=eligible.cpu(),cover=covers,count=counts,budget=size.cpu(),
                        cosine=co.cpu(),energy=energy.cpu(),current_norm=rownorm(current).cpu())
    triples=match(np.load(HERE/'rows1.npz'))
    dump(HERE/'pairs1.json',triples)
    reset(model,ss[0])
    origin=ss[1].get_parameter(HEAD).cuda()*(1-meta['lr']*meta['wd'])
    arms={}
    for arm in ('graft','adam','row','far','near','dose_far','dose_near','frequency','current','diagonal'):
        target=size.clone()
        if arm=='adam':
            target=asize
        if arm in ('far','near') and triples:
            abc=torch.tensor(triples,device='cuda')
            a,b=abc[:,0],abc[:,1 if arm=='far' else 2]
            target[a],target[b]=size[b],size[a]
        if arm.startswith('dose_'):
            target=budgets(size, triples, arm[5:])
        if arm=='frequency':
            target=counts.cuda().double().sqrt()
            target[asize==0]=0
            target*=size.norm()/target.norm()
        if arm in ('diagonal','current'):
            raw=energy.sqrt() if arm=='diagonal' else rownorm(current)
            target[eligible]=raw*size[eligible].norm()/raw.norm()
        if arm!='graft':
            torch.add(origin,adam*(target/asize.masked_fill(asize==0,1)).float()[:,None],out=head)
        gains=[]
        for row,(p,ix,adv) in zip(rows,panel):
            shift=(logp(model,row).gather(1,ix)-p).double()
            gains.append((objective(shift,adv)-adv).sum(1).mean().item())
        arms[arm]=dict(gains=gains,budget_change_energy=float((target-size).square().sum()/size.square().sum()))
    previous=json.loads((HERE.parent/'head_structure/finite1.json').read_text())
    for arm,key in [('graft','graft'),('row','row'),('adam','adam_head')]:
        np.testing.assert_allclose(arms[arm]['gains'],previous['arms'][key],rtol=1e-4,atol=1e-6)
    dump(HERE/'finite1.json',dict(arms=arms,qids=[str(row['qid']) for row in rows]))


if __name__=='__main__':
    main()
