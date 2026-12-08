"""Independently contract a reverse-mode margin gradient with each source."""
import numpy as np
import torch
from data import CACHE,HERE,load,save
from engine import getgrad,rawscore,setup


def main():
    model=setup()
    raw=np.load(HERE/'targets.npz')['targets']
    data=load();checks=[]
    for q in (0,1):
        valid=np.flatnonzero((raw[:,0]==q)&(raw[:,4]>0));idx=int(valid[0])
        x=data[q];t=int(raw[idx,1]);tok=torch.tensor(raw[idx,2:4],device='cuda').long()[None]
        rows=x['pred'][t:t+1].cuda()
        ds=np.load(CACHE/f'question{q}.npz')
        f=np.load(CACHE/f'fullq{q}.npz')
        expected=[ds['own'][ds['self_idx']==idx,0].item(),ds['trajectory'][ds['idx']==idx,0].item(),
                  f['out'][f['idx']==idx,0].item()]
        params=dict(model.named_parameters())
        model.model.train()
        model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        mz=rawscore(model,params,x,rows,tok)
        dm=torch.autograd.grad(mz.sum(),list(params.values()))
        margin={k:v.cpu() for k,v in zip(params,dm)}
        del dm
        model.model.eval();model.model.gradient_checkpointing_disable()
        for source,ref in zip(('self','trajectory','full'),expected):
            if source=='full':
                g=torch.load(CACHE/'full.pt',mmap=True,weights_only=True)
            else:
                g=getgrad(model,x,t if source=='self' else None)
            dot=0.
            for k,v in g.items():
                for a,b in zip(margin[k].flatten().split(655360),v.flatten().split(655360),strict=True):
                    dot+=torch.dot(a.cuda().double(),b.cuda().double()).item()
            del g
            err=abs(dot-ref)/max(1e-8,abs(ref))
            assert err<.01,(q,source,ref,dot,err)
            checks.append(dict(q=q,index=idx,source=source,jvp=ref,reverse_mode=dot,relative_error=err))
    save(HERE/'derivative_checks.json',checks)


if __name__=='__main__':main()
