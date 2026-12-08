"""Cross-fitted teacher-blind Lanczos in student log-probability coordinates."""
import argparse
import hashlib
import time

import numpy as np
import torch
from torch.autograd import forward_ad
from torch.func import functional_call

from common import CACHE, HERE, TEMP, inputs, load_model, prompt_key, write


def fit_questions(fold):
    records = [{},{}]
    for b in range(1,6):
        for f in inputs(b):
            x=torch.load(f,weights_only=True,map_location='cpu')
            s=x['student_prompt_length']
            for row,(tok,mask) in enumerate(zip(x['student_input_ids'],x['student_attention_mask'])):
                key=prompt_key(tok[:s][mask[:s].bool()])
                dest=records[(b+1)%2]
                assert key not in dest
                valid=x['labels'][row,s:].ne(-100).nonzero().flatten()
                valid=valid[mask[s+valid-1].bool()]
                assert len(valid)>0
                offsets=valid[torch.linspace(0,len(valid)-1,min(len(valid),16)).round().long()]
                idx=s+offsets-1
                assert mask[idx].bool().all()
                idx=mask.cumsum(0)[idx]-1
                dest[key]=(tok[mask.bool()],mask.nonzero().flatten(),idx,offsets.tolist(),f.name,row)
    assert records[0].keys().isdisjoint(records[1])
    ordered=sorted(records[fold], key=lambda k:hashlib.sha256(('qwen3-clip-v1'+k).encode()).digest())
    return [(key,*records[fold][key]) for key in ordered[:16]]


class Operator:
    def __init__(self,state,fold):
        self.base,self.actor,self.params=load_model(state,spectral=True)
        self.body=self.base.model
        self.records=[]
        self.descriptions=[]
        self.n=0
        with torch.no_grad():
            for key,tok,positions,rows,offsets,file,row in fit_questions(fold):
                n=len(tok)
                kwargs=dict(input_ids=tok.cuda()[None],position_ids=positions.cuda()[None],
                            attention_mask=torch.full((1,1,n,n),torch.finfo(torch.float32).min,device='cuda').triu_(1),
                            use_cache=False)
                rows=rows.cuda()
                h=self.body(**kwargs)[0][0,rows]
                ids=self.base.lm_head(h).topk(16).indices
                sl=slice(self.n,self.n+ids.numel())
                self.n+=ids.numel()
                self.records.append((kwargs,rows,ids,sl))
                self.descriptions.append(dict(prompt_hash=key,file=file,row=row,response_offsets=offsets))
        self.sizes=[p.numel() for p in self.params.values()]

    def probs(self,h,ids):
        return (self.base.lm_head(h)/TEMP).log_softmax(-1).gather(1,ids)

    @torch.no_grad()
    def jvp(self,grad):
        self.body.eval()
        self.body.gradient_checkpointing_disable()
        out=torch.empty(self.n,device='cuda')
        with forward_ad.dual_level():
            dual={k:forward_ad.make_dual(p,g.reshape_as(p)) for (k,p),g in zip(self.params.items(),grad.split(self.sizes))}
            for kwargs,rows,ids,sl in self.records:
                h=functional_call(self.body,dual,(),kwargs)[0][0,rows]
                out[sl]=forward_ad.unpack_dual(self.probs(h,ids)).tangent.flatten()
        return out

    def vjp(self,vector):
        self.body.train()
        self.body.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.body.zero_grad(set_to_none=True)
        for kwargs,rows,ids,sl in self.records:
            h=self.body(**kwargs)[0][0,rows]
            self.probs(h,ids).backward(vector[sl].reshape_as(ids))
        grad=torch.cat([p.grad.flatten() for p in self.params.values()])
        self.body.zero_grad(set_to_none=True)
        return grad


def run(state,fold):
    start=time.monotonic()
    torch.backends.cuda.matmul.allow_tf32=True
    op=Operator(state,fold)
    q=torch.randn(op.n,device='cuda',generator=torch.Generator(device='cuda').manual_seed(42+fold))
    q/=q.norm()
    basis=[];products=[];history=[]
    for i in range(64):
        basis.append(q)
        g=op.vjp(q)
        y=op.jvp(g)
        energy=g.double().square().sum().item()
        adj=abs(torch.dot(q.double(),y.double()).item()/energy-1)
        if adj>.01:
            raise ArithmeticError(('adjoint',adj))
        products.append(y)
        Q=torch.stack(basis).double()
        Y=torch.stack(products).double()
        H=Q@Y.T
        eig,V=torch.linalg.eigh((H+H.T)*.5)
        u=V[:,-1]@Q
        r=(V[:,-1]@Y-eig[-1]*u).norm().item()/eig[-1].item()
        history.append(dict(iteration=i+1,relative_residual=r,adjoint_error=adj,leading=eig[-1].item()))
        print(state,fold,'iter',i+1,'residual',r,flush=True)
        if i>=3 and r<.014:
            break
        z=y.double()
        for _ in range(2):
            z-=Q.T@(Q@z)
        q=(z/z.norm()).float()
    g=op.vjp(u.float())
    norm=g.double().norm().item()
    verified=(op.jvp(g).double()/(norm*norm)-u).norm().item()
    if verified>=.02:
        raise ArithmeticError(('eigenvector',verified))
    v=g/norm
    final=CACHE/f'axis_{state}_{fold}.pt'
    tmp=final.with_suffix('.partial')
    torch.save(v.cpu(),tmp)
    tmp.replace(final)
    write(HERE/f'fit_{state}_{fold}.json',dict(state=state,fit_fold=fold,positions=op.n//16,
          questions=op.descriptions,history=history,verified_relative_residual=verified,
          axis_norm=v.double().norm().item(),seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('state');parser.add_argument('fold',type=int)
    a=parser.parse_args()
    run(a.state,a.fold)
