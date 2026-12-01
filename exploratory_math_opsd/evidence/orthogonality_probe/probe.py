"""Run one GPU lane per process, then aggregate stored per-position diagnostics."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import torch
from peft import get_peft_model_state_dict
from safetensors.torch import load_file

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('frozen_probe',HERE.parent/'r_finite_probe/probe.py')
frozen=importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen)
STEPS=(0,25,50,75,100,200)
MASKS=('dynamic','fixed')
FIELDS=('size_A','cos','dir','geo','Cq','Cp','E','S','dot','norm_U','norm_G','den','uniform','product_error','dot_error')


def scalars(q,p,a):
    u=~a
    qm=(q*u).sum(1,keepdim=True)
    b=(p*a).sum(1,keepdim=True)
    qu=q*u/qm
    pu=p*u/(p*u).sum(1,keepdim=True)
    pa=p*a/torch.where(b>0,b,1.)
    delta=qu-pu
    gu=qm*delta
    gg=qm*b*(pu-pa)
    norm=lambda x:torch.linalg.vector_norm(x,dim=1)
    nu,ng=norm(gu),norm(gg)
    den=nu*ng
    dot=(gu*gg).sum(1)
    ok=den>0
    nan=float('nan')
    cos=torch.where(ok,dot/den,nan)
    direction=torch.where(ok,(delta*pu).sum(1)/(norm(delta)*norm(pu)),nan)
    geometry=torch.where(ok,norm(pu)/torch.hypot(norm(pu),norm(pa)),nan)
    cq,cp,e=[x.square().sum(1) for x in (qu,pu,delta)]
    s=cq-cp-e
    error=(dot-qm[:,0].square()*b[:,0]*s/2).abs()
    product=(cos-direction*geometry).abs()
    assert not ok.any() or product[ok].max()<1e-11
    assert error.max()<2e-12
    return torch.stack((a.sum(1),cos,direction,geometry,cq,cp,e,s,dot,nu,ng,den,
                        1./u.sum(1).double(),product,error),dim=-1)


@torch.inference_mode()
def run(lane,lanes):
    manifest=frozen.read(HERE.parent/'internalization/inputs.json')
    samples={}
    for name,digest in manifest['archives'].items():
        path=frozen.CACHE/name
        assert frozen.sha(path)==digest
        if name.startswith('rollouts'):
            for idx,p,_,y in frozen.load(path):
                assert idx not in samples
                samples[idx]=p,y
    assert len(samples)==1500 and sum(len(y) for p,y in samples.values())==1185192
    actor,base,verified=frozen.actors('cuda')
    for k in (25,50,75):
        path=frozen.ROOT/f'run/R/checkpoint-{k}'
        ck=path/'adapter_model.safetensors'
        assert frozen.sha(ck)==manifest['adapters'][f'R@{k}'] and frozen.read(path/'trainer_state.json')['global_step']==k
        name=f'step{k}'
        actor.load_adapter(str(path),adapter_name=name,is_trainable=False)
        actual=get_peft_model_state_dict(actor,adapter_name=name,save_embedding_layers=False)
        saved=load_file(str(ck))
        assert actual.keys()==saved.keys() and all(torch.equal(v.cpu(),saved[key]) for key,v in actual.items())
        verified[k]=frozen.sha(ck)
    arrays=[]; ids=[]; offsets=[]
    for idx in sorted(samples)[:100][lane::lanes]:
        p,y=samples[idx]
        tokens=torch.tensor([p+y],device='cuda')
        h0=frozen.load(frozen.CACHE/f'features-{idx}.pt')['h'].cuda()
        ht=frozen.load(frozen.ROOT/f'run/internalization-v1/teacher/{idx}.pt').cuda()
        hs=[h0]
        for step in STEPS[1:]:
            actor.set_adapter(f'step{step}')
            hs.append(base.model(tokens,attention_mask=torch.ones_like(tokens),use_cache=False).last_hidden_state[0,len(p)-1:-1])
        assert all(h.shape==ht.shape for h in hs) and len(ht)==len(y)
        for j in range(0,len(y),8):
            def lp(h):return (base.lm_head(h[j:j+8]).double()/1.1).log_softmax(-1)
            lq=lp(ht);q=lq.exp()
            states=[]
            for step,h in zip(STEPS,hs):
                ls=lp(h);student=ls.exp();a=q*(lq-ls)>.05
                dynamic=scalars(q,student,a)
                if step==0: a0=a
                fixed=dynamic if step==0 else scalars(q,student,a0)
                states.append(torch.stack((dynamic,fixed),dim=1))
            arrays.append(torch.stack(states,dim=1).cpu().numpy())
        ids.extend([idx]*len(y));offsets.extend(range(len(y)))
        print(idx,len(y),flush=True)
    np.savez_compressed(HERE/f'positions-{lane}.npz',values=np.concatenate(arrays),question=ids,offset=offsets,
                        steps=STEPS,masks=MASKS,fields=FIELDS)
    if lane==0:
        (HERE/'inputs.json').write_text(json.dumps(dict(archives=manifest['archives'],adapters=verified,
            questions=sorted(samples)[:100],precision='BF16 archived hidden states and checkpoint/LM head forwards, FP64 distributions'),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--lane',type=int,required=True)
    parser.add_argument('--lanes',type=int,default=4)
    args=parser.parse_args()
    run(args.lane,args.lanes)
