import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from temporal_replay import inverse, measure
from compare import BASE, HEAD, panels, snapshots
from prepare import trajectories


def labels(bank):
    chosen = bank['chosen']
    prompts = trajectories(25)
    assert len(set(tuple(prompts[i][0]) for i in chosen)) == len(chosen) == 16
    ends = np.cumsum([len(prompts[i][1]) for i in chosen])
    owner = np.searchsorted(ends, bank['indices'], side='right')
    assert set(owner) == set(range(16))
    return torch.as_tensor(owner % 2)


def feedback(x,y,w,t):
    lp = (x@w.T).double().log_softmax(1)
    p, ix = lp.topk(16)
    q = (y@t.T).double().log_softmax(1).gather(1,ix)
    return lp,ix,p.softmax(1)*(q-p)


def source(x,y,w,t):
    grad = torch.zeros_like(w)
    for a,b in zip(x.split(48),y.split(48)):
        lp,ix,adv = feedback(a,b,w,t)
        loss_grad = lp.exp()*adv.sum(1,keepdim=True)
        loss_grad.scatter_add_(1,ix,-adv)
        grad.addmm_(loss_grad.float().T,a,alpha=1/len(x))
    return grad,x.double().T@x.double()/len(x)


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    bank, held = panels(25)
    w = snapshots(25,'cpu')[0].get_parameter(HEAD)
    with safe_open(str(BASE.parent/'teacher/model.safetensors'),framework='pt') as f:
        teacher = f.get_tensor(HEAD).float()
    split=labels(bank)
    x,y=bank['student'][:4096],bank['teacher'][:4096]
    donors=[source(x[split==i],y[split==i],w,teacher) for i in range(2)]
    cache=[]
    pos=0
    for n in held['lengths']:
        a=held['student'][pos:pos+n]
        cache.append((a,*feedback(a,held['teacher'][pos:pos+n],w,teacher)))
        pos+=n
    ref=json.loads((HERE.parents[1]/'kl_followup/comparison26.json').read_text())
    target=ref['panels']['independent']['target']
    beta=.9
    output=dict(token_counts=split.bincount().tolist(),donor_ids=bank['chosen'],
                qids=held['qids'],target=target,beta=beta,orders={})
    lines=['# Fixed-student temporal geometry control','','Equal full-vocabulary KL, higher native objective gain is better. Intervals are paired over the same 32 held questions.','','|Order|Arm|Gain|Difference vs current [95% CI]|','|---|---|---:|---|']
    for first in (0,1):
        (a,ca),(b,cb)=donors[first],donors[1-first]
        ia,ib=inverse(ca),inverse(cb)
        m=(beta*a+b)/(1+beta)
        arms={}
        for name in ('history_current','current','paired','joint','crossed'):
            if name=='history_current': d=m@ib
            elif name=='current': d=b@ib
            elif name=='paired': d=(a@ia).mul_(beta).addmm_(b,ib)
            elif name=='crossed': d=(a@ib).mul_(beta).addmm_(b,ia)
            else: d=m@inverse((beta*ca+cb)/(1+beta))
            arms[name]=measure(cache,d,target)
            del d
            print(first,name,arms[name]['gain'],flush=True)
        adjusted={}
        for name,arm in arms.items():
            v=np.array(arm['observations'])
            assert abs(v[:,1].mean()-target)<=max(1e-13,1.01e-6*target)
            adjusted[name]=v[:,0]-(v[:,1]-v[:,1].mean())*v[:,2].mean()/v[:,3].mean()
        draws=np.random.default_rng(42).integers(0,len(held['qids']),(10000,len(held['qids'])))
        contrasts={}
        for name in arms:
            for base in ('current','crossed','joint'):
                delta=adjusted[name]-adjusted[base]
                contrasts[f'{name}-{base}']=[delta.mean(),*np.quantile(delta[draws].mean(1),[.025,.975])]
            mid,lo,hi=contrasts[f'{name}-current']
            lines.append(f'|{first} first|{name}|{arms[name]["gain"]:.8f}|{mid:+.8f} [{lo:+.8f}, {hi:+.8f}]|')
        output['orders'][str(first)]=dict(arms=arms,contrasts=contrasts)
    lines.append('')
    for k,r in output['orders'].items():
        mid,lo,hi=r['contrasts']['paired-crossed']
        lines.append(f'Order {k} first, paired minus crossed {mid:+.8f} [{lo:+.8f}, {hi:+.8f}].')
    (HERE/'results.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
