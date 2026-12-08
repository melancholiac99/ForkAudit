"""Full FP32 AdamW state across spare devices, with BF16 compute weights."""
import json
import os
import shutil
import zlib
from pathlib import Path

import torch
from safetensors import safe_open

from common import ROOT,STUDENT,design,save


class Adam:
    def __init__(self,net):
        self.net=net
        self.state=[]
        for p in net.parameters():
            master=p.detach().to('cuda:2',torch.float32)
            self.state.append((master,torch.zeros_like(master),
                               torch.zeros_like(master,device='cuda:1')))

    @torch.no_grad()
    def step(self,step,rows,grads):
        norm=(sum(g.norm().double().square() for g in grads)**.5).item()/rows
        if not 0<norm<float('inf'):raise ValueError(f'gradient norm {norm}')
        scale=min(1.,1/(norm+1e-6))/rows
        for p,acc,(w,m,v) in zip(self.net.parameters(),grads,self.state):
            for weight,mean,square,raw,live in zip(*(x.reshape(-1).split(2**22) for x in (w,m,v,acc,p))):
                grad=raw.to('cuda:2',torch.float32)*scale
                mean.lerp_(grad,.1)
                grad2=grad.to('cuda:1')
                square.mul_(.999).addcmul_(grad2,grad2,value=.001)
                denom=square.to('cuda:2').sqrt_().div_((1-.999**step)**.5).add_(1e-8)
                weight.mul_(1-1e-8).addcdiv_(mean,denom,value=-1e-6/(1-.9**step))
                live.copy_(weight)
            p.grad=None
        return norm


def weights(net,arm,step):
    n=sum(p.numel() for p in net.parameters())
    path=ROOT/'live.bf16'
    if not path.exists() and shutil.disk_usage(ROOT).free < n*2+256*2**20:
        raise OSError('insufficient space for the live BF16 policy')
    raw=torch.from_file(str(path),shared=True,size=n,dtype=torch.bfloat16)
    offset=0; layout=[]
    for name,p in net.named_parameters():
        count=p.numel()
        raw[offset:offset+count].copy_(p.detach().flatten())
        layout.append((name,offset,count,list(p.shape)))
        offset+=count
    del raw
    meta=ROOT/'live.json'
    save(meta,dict(arm=arm,step=step,size=n,path=str(path),layout=layout,sha256=design.sha(path)))
    return str(meta)


def archive(net,arm):
    import numpy as np
    index=design.read(STUDENT/'model.safetensors.index.json')['weight_map']
    dest=ROOT/arm/'weights.xor'
    rows=[]
    with dest.with_suffix('.partial').open('wb') as out:
        for name,p in net.named_parameters():
            with safe_open(STUDENT/index[name],framework='pt') as f:
                base=f.get_tensor(name).view(torch.int16).numpy()
                delta=np.bitwise_xor(base,p.detach().cpu().view(torch.int16).numpy())
                blob=zlib.compress(delta.tobytes(),level=1)
                rows.append((name,list(delta.shape),out.tell(),len(blob)))
                out.write(blob)
    dest.with_suffix('.partial').replace(dest)
    save(dest.with_suffix('.json'),dict(layout=rows,sha256=design.sha(dest)))
