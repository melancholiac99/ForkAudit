"""Three disposable first AdamW steps at their original and matched actual displacements."""
import argparse
import gc
import math
import subprocess

import numpy as np
import torch
from safetensors import safe_open
from score_step import load_design, unit_scores
from design import HERE, WORK, STUDENT, digest, read, save
from common import model
from student_eval import student_margins

ARMS=('Strict','Mismatch','Combined')
LR=1e-6
EPS=1e-8
DECAY=.01
BLOCK=262144


def available_device():
    if not torch.cuda.is_available():return 'cpu'
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
    empty=[int(n) for n,m in (s.split(',') for s in raw.splitlines()) if int(m)<200]
    return 'cuda:'+str(empty[0]) if empty else 'cpu'


def grad_file(arm,name):
    return WORK/(arm+'.'+name+'.npy')


def grads(net,train,teacher,arm,device):
    net.zero_grad(set_to_none=True)
    count=sum(z['kind']==arm for r in train for z in r['units'])
    selected=[]
    for r,qs in zip(train,teacher):
        subset=[(z,q) for z,q in zip(r['units'],qs) if z['kind']==arm]
        row=dict(r,units=[z for z,q in subset])
        lp=unit_scores(net,row,'S',device)
        scores=torch.tensor([q for z,q in subset],device=device)
        n=torch.tensor([z['e']-z['s'] for z,q in subset],device=device)
        feedback=scores-lp.detach()
        loss=-(feedback/n*lp).sum()/count
        loss.backward()
        selected.extend(dict(question=r['index'],start=z['s'],stop=z['e'],teacher=float(q),student=float(p))
                        for (z,q),p in zip(subset,lp.detach().cpu()))
        del lp,loss
    for name,p in net.named_parameters():
        if p.grad is None:raise ValueError(name)
        np.save(grad_file(arm,name),p.grad.cpu().numpy())
        p.grad=None
    return selected


def chunks(net,arm,device,base):
    """Bound temporary storage; only the active chunk of each saved gradient is transferred."""
    for name,p in net.named_parameters():
        names=ARMS[:2] if arm=='Combined' else [arm]
        gradients=[np.load(grad_file(k,name),mmap_mode='c').reshape(-1) for k in names]
        weights=base.get_tensor(name).reshape(-1) if base else None
        for i in range(0,p.numel(),BLOCK):
            sl=slice(i,i+BLOCK)
            grad=torch.from_numpy(gradients[0][sl]).to(device)
            if len(gradients)==2:
                grad=(grad+torch.from_numpy(gradients[1][sl]).to(device))*.5
            yield grad,(weights[sl].to(device=device,dtype=torch.float32) if base else None),p.view(-1)[sl]


def gradient_norm(net,arm,device):
    total=torch.zeros((),device=device,dtype=torch.float64)
    for g,_,_ in chunks(net,arm,device,None):
        total+=g.double().square().sum()
    return math.sqrt(total.item())


def first_step_delta(w,g,clip):
    g=g*clip
    return -LR*(g/(g.abs()+EPS)+DECAY*w)


@torch.no_grad()
def apply_step(net,arm,device,clip,scale):
    total=torch.zeros((),device=device,dtype=torch.float64)
    with safe_open(str(STUDENT/'model.safetensors'),framework='pt',device='cpu') as initial:
        for g,w,p in chunks(net,arm,device,initial):
            # Match measured FP32 displacement, including elementwise parameter rounding.
            delta=(w+first_step_delta(w,g,clip))-w
            p.copy_(w+scale*delta)
            total+=(p-w).double().square().sum()
    return math.sqrt(total.item())


def main(device):
    design=load_design()
    teacher=read(WORK/'teacher.json')
    assert teacher['design']==digest(WORK/'design.json')
    if device=='auto':device=available_device()
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    print('student device',device,flush=True)
    net=model(STUDENT,device,torch.float32)
    train=design['train']; cases=design['pairs']
    base=student_margins(net,cases,device)
    print("scored Base",len(base),flush=True)
    result=dict(design=digest(WORK/'design.json'),teacher=digest(WORK/'teacher.json'),device=device,
                base=base,training={},arms={})
    for arm in ARMS[:2]:
        result['training'][arm]=grads(net,train,teacher['train'],arm,device)
        print('gradient complete',arm,flush=True)
    gc.collect()
    for arm in ARMS:
        norm=gradient_norm(net,arm,device)
        assert math.isfinite(norm) and norm>0
        clip=min(1.,1./(norm+1e-6))
        displacement=apply_step(net,arm,device,clip,1.)
        original=student_margins(net,cases,device)
        if arm=='Strict':
            target=displacement
            scaled,matched=displacement,original
        else:
            scaled=apply_step(net,arm,device,clip,target/displacement)
            matched=student_margins(net,cases,device)
        assert abs(scaled-target)/target<0.001
        result['arms'][arm]=dict(grad_norm=norm,displacement=displacement,matched_displacement=scaled,
                                 scale=target/displacement,raw=original,matched=matched)
        save(WORK/'updates.json',result)
        print('measured',arm,norm,displacement,scaled,flush=True)
    print('all three updates complete',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='auto')
    main(parser.parse_args().device)
