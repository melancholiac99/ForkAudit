"""Frozen full-vocabulary diagnostic. Each completed question can be reused."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from archived import HERE, ORIGINAL

sys.path.insert(0,str(ORIGINAL))
import probe as original

CACHE=Path('/mnt/data3/ForkAudit/repulsion-question-stats-'+('gpu' if torch.cuda.is_available() else 'v2'))
STEPS=(0,100,200)
SUBSETS=('all','empty','nonempty','multi')
NAMES=('positions','U_l1','U_l2','A_l1','G_l1','G_l2','R_l1',
       'UG_cos_sum','UG_defined','UR_cos_sum','UR_defined','GR_cos_sum','GR_defined',
       'augmented_cos_sum','augmented_defined')


def metrics(lt,lp):
    q,p=lt.exp(),lp.exp()
    m=q*(lt-lp)>.05
    n=m.sum(-1)
    qa=(q*m).sum(-1,keepdim=True)
    qu=(q*~m).sum(-1,keepdim=True)
    b=(p*m).sum(-1,keepdim=True)
    pu=(p*~m)/(p*~m).sum(-1,keepdim=True)
    pa=(p*m)/torch.where(b>0,b,1.)
    gu=q*~m-qu*pu
    ga=torch.where((n>=2)[:,None],q*m-qa*pa,0.)
    gg=qu*b*(pu-pa)
    r=gu+gg
    assert torch.allclose(r,q*~m-qu*p,atol=2e-12,rtol=0)
    def l1(x):return x.abs().sum(-1)
    def cosine(x,y):
        den=x.norm(dim=-1)*y.norm(dim=-1)
        return torch.where(den>0,(x*y).sum(-1)/torch.where(den>0,den,1.),0.).clamp(-1,1), (den>0).double()
    fields=torch.stack((torch.ones_like(n),l1(gu),gu.norm(dim=-1),l1(ga),l1(gg),gg.norm(dim=-1),l1(r),
                        *cosine(gu,gg),*cosine(gu,r),*cosine(gg,r),*cosine(r,r+ga)),dim=1)
    return n,torch.stack([fields[s].sum(0) for s in (n>=0,n==0,n>0,n>=2)])


@torch.inference_mode()
def measure(device,lane,lanes):
    cfg=original.read(ORIGINAL/'config.json')
    data={}
    for name,digest in cfg['archives'].items():
        path=original.CACHE/name
        assert original.sha(path)==digest
        if name.startswith('rollouts'):
            for i,p,_,a in original.load(path):
                assert i not in data
                data[i]=(p,a)
    assert len(data)==1500 and sum(len(y) for p,y in data.values())==1185192
    model,base,_=original.actors(device)
    CACHE.mkdir(exist_ok=True)
    for i in sorted(data)[lane::lanes]:
        dest=CACHE/f'{i}.npz'
        if dest.exists():continue
        prompt,ans=data[i]
        ids=torch.tensor([prompt+ans],device=device)
        ht=original.load(original.ROOT/f'run/internalization-v1/teacher/{i}.pt').to(device)
        h0=original.load(original.CACHE/f'features-{i}.pt')['h'].to(device)
        states=[h0]
        for k in STEPS[1:]:
            model.set_adapter(f'step{k}')
            states.append(base.model(ids,attention_mask=torch.ones_like(ids),use_cache=False).last_hidden_state[0,len(prompt)-1:-1])
        sums=torch.zeros((3,len(SUBSETS),len(NAMES)),dtype=torch.float64,device=device)
        sizes=[[] for _ in STEPS]
        with np.load(original.WORK/f'{i}.npz') as ref:
            for start in range(0,len(ans),16):
                def distribution(h):
                    return (base.lm_head(h[start:start+16]).double()/1.1).log_softmax(-1)
                lt=distribution(ht)
                for j,h in enumerate(states):
                    n,vals=metrics(lt,distribution(h))
                    sizes[j].extend(n.tolist())
                    sums[j]+=vals
            mismatches=[np.count_nonzero(np.asarray(counts)!=ref[f'n{k}']) for k,counts in zip(STEPS,sizes)]
        tmp=dest.with_suffix('.tmp.npz')
        np.savez(tmp,sums=sums.cpu().numpy(),size_disagreements=mismatches,device=device)
        tmp.replace(dest)


def summarize():
    paths=sorted(CACHE.glob('[0-9]*.npz'))
    assert len(paths)==1500
    total=np.zeros((3,len(SUBSETS),len(NAMES)))
    deviations=np.zeros(3,dtype=np.int64)
    devices=set()
    for p in paths:
        with np.load(p) as z:
            total+=z['sums']
            deviations+=z['size_disagreements']
            devices.add(str(z['device']))
    assert len(devices)==1
    result={}
    for i,k in enumerate(STEPS):
        result[k]={}
        for j,s in enumerate(SUBSETS):
            v=dict(zip(NAMES,total[i,j].tolist()))
            if s=='all':assert v['positions']==1185192
            for name in ('UG','UR','GR','augmented'):
                defined=v.pop(name+'_defined')
                v[name+'_cos_mean']=v.pop(name+'_cos_sum')/defined if defined else None
                v[name+'_undefined']=v['positions']-defined
            for name in ('U','G','R'):
                den=v[name+'_l1']
                v['A_l1_over_'+name]=v['A_l1']/den if den else None
            if i:
                prev=total[i-1,j]
                v['relative_change_from_previous']={key:v[key]/prev[NAMES.index(key)]-1 if prev[NAMES.index(key)] else None for key in ('U_l1','U_l2','G_l1','G_l2')}
            result[k][s]=v
    result['backend']=devices.pop()
    result['cardinality_disagreements_vs_original']=dict(zip(STEPS,deviations.tolist()))
    (HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--lane',type=int,default=0)
    parser.add_argument('--lanes',type=int,default=1)
    parser.add_argument('--summarize',action='store_true')
    a=parser.parse_args()
    if a.summarize:summarize()
    else:measure(a.device,a.lane,a.lanes)
