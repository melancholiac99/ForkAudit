"""Stream the output-head interventions in vocabulary tiles on CPU."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'kl_followup'))
from features import panels, snapshots, BASE
from head_response import HEAD, DELAY, ROOT, objective

ARMS = ('graft','full','cap3','row','hier','global_hier','core')


def resized(base, geo):
    b = geo.norm(dim=1, keepdim=True)
    return torch.where(b>0, geo*(base.norm(dim=1,keepdim=True)/b.masked_fill(b==0,1)), base)


def split_direction(m, d, mask, copy_core):
    hi, lo = m*mask, m*(~mask)
    return (hi if copy_core else resized(hi,d*mask)) + resized(lo,d*(~mask))


def row_mask(m):
    size = ((m!=0).sum(1)+9)//10
    order = m.abs().argsort(dim=1,descending=True,stable=True)
    return torch.empty_like(m,dtype=torch.bool).scatter_(1,order,torch.arange(m.shape[1])[None]<size[:,None])


def cutoff(m):
    # Include zeros below the threshold in the order statistic.
    size = (m.count_nonzero().item()+9)//10
    assert size>0
    mag = m.abs().numpy().reshape(-1)
    kth = len(mag)-size
    mag.partition(kth)
    threshold = float(mag[kth])
    return threshold, size-int((mag>threshold).sum()), size


@torch.inference_mode()
def run(step):
    bank, held = panels(step)
    ends = np.cumsum([0]+held['lengths'])
    assert min(np.diff(ends))>=4
    sel = np.concatenate([a+np.linspace(0,b-a-1,4,dtype=int) for a,b in zip(ends,ends[1:])])
    x,y = held['student'][sel], held['teacher'][sel]
    ss = snapshots(step,'cpu')
    weight = ss[1 if step==1 else 0].get_parameter(HEAD)
    m = ss[3].get_parameter(HEAD)
    if step==25:
        clip=json.loads((HERE.parents[1]/'delayed_feedback/selection.json').read_text())['clip_factors'][2]
        beta=json.loads((ROOT/'formal/snapshots/25/0.json').read_text())['betas'][0]
        grad=torch.load(DELAY/'B'/f'{HEAD}.pt',map_location='cpu',mmap=True)
        m=m.mul(beta).add_(grad,alpha=-(1-beta)*clip)
    prior=json.loads((HERE.parent/f'step{1 if step==1 else 26}.json').read_text())
    refscale=-prior['radius']/m.norm(dtype=torch.float64).item()
    h=bank['student'][:4096].double()
    c=h.T@h/len(h)
    eig,b=torch.linalg.eigh(c)
    ridge=c.diag().mean().item()
    cap=max(ridge,float((eig[-1]-3*eig[0])/2))
    inv,guard=[((b*(r/(eig+r)))@b.T).float() for r in (ridge,cap)]
    lp=(x@weight.T).double().log_softmax(1)
    p,ix=lp.topk(16)
    with safe_open(str(BASE.parent/'teacher/model.safetensors'),framework='pt') as f:
        q=(y@f.get_tensor(HEAD).float().T).double().log_softmax(1).gather(1,ix)
    adv=p.softmax(1)*(q-p)
    prob=lp.exp()
    threshold,ties,k=cutoff(m)
    shifts={a:torch.empty(len(x),len(m)) for a in ARMS}
    energy=np.zeros(3)
    selected=0
    for i in range(0,len(m),512):
        z=m[i:i+512]; d=z@inv
        mask=z.abs()>threshold
        if ties:
            where=(z.abs()==threshold).flatten().nonzero().flatten()[:ties]
            mask.view(-1)[where]=True
            ties-=len(where)
        selected+=int(mask.sum())
        per=row_mask(z)
        energy+=np.array([v.norm(dtype=torch.float64).square().item() for v in (z,z*mask,z*per)])
        arms=(z,d,z@guard,resized(z,d),split_direction(z,d,per,False),
              split_direction(z,d,mask,False),split_direction(z,d,mask,True))
        for name,u in zip(ARMS,arms):
            shifts[name][:,i:i+len(z)]=x@u.T
            if name in ('row','hier','global_hier','core'):
                torch.testing.assert_close(u.norm(dim=1),z.norm(dim=1),rtol=5e-6,atol=1e-20)
    assert selected==k and ties==0
    scores={}
    target=None
    for arm in ARMS:
        delta=shifts.pop(arm).double()*refscale
        delta-=(prob*delta).sum(1,keepdim=True)
        scale=1.
        for _ in range(32):
            logits=lp+scale*delta
            norm=logits.logsumexp(1)
            kl=norm.mean().item()
            if target is None:target=kl
            if abs(kl-target)<=max(1e-13,1e-6*target):break
            slope=(logits.softmax(1)*delta).sum(1).mean().item()
            scale=float(np.clip(scale-(kl-target)/slope,scale*.25,scale*2))
        else:raise RuntimeError('KL mismatch')
        gain=(objective(scale*delta.gather(1,ix)-norm[:,None],adv)-adv).sum(1).reshape(-1,4).mean(1)
        scores[arm]=dict(dose=scale,kl=kl,per_question=gain.tolist(),mean=gain.mean().item())
    contrasts={}
    draws=np.random.default_rng(42).integers(32,size=(10000,32))
    for a,b in [('core','row'),('hier','row'),('core','hier'),('core','global_hier'),('core','cap3'),('hier','cap3')]:
        diff=np.subtract(scores[a]['per_question'],scores[b]['per_question'])
        contrasts[a+'-'+b]=dict(delta=diff.mean(),ci=np.quantile(diff[draws].mean(1),[.025,.975]).tolist())
    out=dict(question_ids=held['qids'],indices=sel.tolist(),target_kl=target,
             global_core_share=energy[1]/energy[0],row_core_share=energy[2]/energy[0],scores=scores,contrasts=contrasts)
    (HERE/f'step{1 if step==1 else 26}.json').write_text(json.dumps(out,indent=2)+'\n')
    print(step,{a:v['mean'] for a,v in scores.items()},flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    for step in (1,25):run(step)
