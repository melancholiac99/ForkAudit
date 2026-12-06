import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

D=Path(__file__).resolve().parent
source=D.parent/'exploratory_teacher_shift_recovery'/'independent_rollouts'
sys.path.insert(0,str(source))
from run import model
from score import logits

cache=Path(os.environ.get('SUBSPACE_CACHE','/mnt/data3/ForkAudit/teacher-shift-subspace'))
cache.mkdir(parents=True,exist_ok=True)
groups=['Math','WildChat']
ks=[1,4,8,16,32,64]
seeds=[11,22,33]
def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False)+'\n')
def center(x):
    return x-x.mean(-1,keepdim=True)
def split():
    rng=np.random.default_rng(20261208)
    records={}
    for g,file in zip(groups,['Self.json','WildChat.json']):
        data=json.loads((source/file).read_text())
        names=sorted({r['name'] for r in data})
        fold={str(n):i%2 for i,n in enumerate(rng.permutation(names))}
        records[g]=[dict(i=r['i'],name=r['name'],fold=fold[r['name']],pos=np.rint(np.linspace(0,len(r['ids'])-1,min(32,len(r['ids'])))).astype(int).tolist()) for r in data]
    save(D/'states.json',records)
def extract(g):
    ms=[model(m) for m in ('student','teacher')]
    data=json.loads((source/('Self.json' if g=='Math' else 'WildChat.json')).read_text())
    rows=json.loads((D/'states.json').read_text())[g]
    for i,r in enumerate(data):
        p=r['prompt_ids']
        s,t=logits(ms,[p+r['ids']],[[len(p)-1+j for j in rows[i]['pos']]])
        torch.save((s.cpu(),t.cpu()),cache/f'{g}_{i}.pt')
    if g=='Math':
        for seed in seeds:
            gen=torch.Generator(device='cuda').manual_seed(seed)
            v=sum(m.lm_head.weight.float()@torch.randn(m.config.hidden_size,64,device='cuda',generator=gen) for m in ms)
            b=torch.linalg.qr(v-v.mean(0)).Q.T.contiguous()
            torch.save(b.cpu(),cache/f'head{seed}.pt')
def load_rows(g,f):
    rows=[r for r in json.loads((D/'states.json').read_text())[g] if r['fold']==f]
    pairs=[torch.load(cache/f"{g}_{r['i']}.pt",map_location='cuda') for r in rows]
    s,t=[torch.cat(a) for a in zip(*pairs)]
    names=[r['name'] for r in rows for _ in r['pos']]
    return s,t,names
def fit(g,testfold):
    s,t,_=load_rows(g,1-testfold)
    d=center(t-s)
    torch.save(d.mean(0).cpu(),cache/f'mean_{g}_{testfold}.pt')
    spectra={}
    for kind,x in [('delta',d),('logits',center(s))]:
        x=x.double()
        eig,u=torch.linalg.eigh(x@x.T)
        eig=eig.flip([0]).clamp_min(0)
        b=(u.flip([1])[:,:64].T@x)/eig[:64].sqrt()[:,None]
        err=(b@b.T-torch.eye(64,device='cuda')).abs().max().item()
        assert err<1e-7
        torch.save(b.float().cpu(),cache/f'{kind}_{g}_{testfold}.pt')
        spectra[kind]=dict(singular=eig.sqrt().tolist(),energy={k:(eig[:k].sum()/eig.sum()).item() for k in ks},orth_error=err,n=len(x))
    save(D/f'spectrum_{g}_{testfold}.json',spectra)
def basis(name,f):
    path=cache/(name+'.pt' if name.startswith('head') else f'{name}_{f}.pt')
    return torch.load(path,map_location='cuda')
def kl(t,z):
    l=t.double().log_softmax(-1)
    return (l.exp()*(l-z.double().log_softmax(-1))).sum(-1)
def evaluate(g,f):
    s,t,names=load_rows(g,f)
    d=center(t-s)
    base=kl(t,s)
    assert kl(t,s.double()+d.double()).abs().max()<1e-8
    out={'base':base.tolist(),'names':names,'zero':base.tolist(),'full':kl(t,s.double()+d.double()).tolist()}
    for n in [f'head{i}' for i in seeds]+[f'{kind}_{src}' for src in groups for kind in ['delta','logits','mean']]:
        b=basis(n,f)
        if n.startswith('mean'):
            out[n]=kl(t,s+b).tolist()
            continue
        c=d@b.T
        for k in ks:
            out[f'{n}:{k}']=kl(t,s+(c[:,:k]@b[:k])).tolist()
    save(D/f'eval_{g}_{f}.json',out)
if __name__=='__main__':
    torch.set_float32_matmul_precision('highest')
    with torch.inference_mode():
        cmd=sys.argv[1]
        if cmd=='split':split()
        elif cmd=='extract':extract(sys.argv[2])
        else:globals()[cmd](sys.argv[2],int(sys.argv[3]))
