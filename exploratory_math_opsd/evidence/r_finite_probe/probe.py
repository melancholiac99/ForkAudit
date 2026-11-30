"""Frozen OPSD gradients on the original paired prefixes. No generation or optimizer."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM
from peft import PeftModel,get_peft_model_state_dict
from safetensors.torch import load_file

HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/data/ForkAudit/math-opsd')
WORK=Path('/mnt/data3/ForkAudit/r-finite-rows')
CACHE=ROOT/'run/P-projector'
CHECKS={100:ROOT/'run/R/checkpoint-100',200:ROOT/'run/R-extension/checkpoint-200'}
read=lambda p:json.loads(p.read_text())


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()


def load(path):
    return torch.load(path,weights_only=True,map_location='cpu')


def actors(device):
    hashes=read(HERE.parent/'internalization/inputs.json')['adapters']
    expected={100:hashes['R@100'],200:read(ROOT/'run/R-extension/extended.json')['adapters']['200']}
    assert expected[200]=='344f37ba8428ff31da7067f11b0c52ee3c58e693e219afdd175ec5a62c22d6a9'
    base=AutoModelForCausalLM.from_pretrained(ROOT/'models/Qwen3-1.7B',torch_dtype=torch.bfloat16,
            attn_implementation='flash_attention_2' if device=='cuda' else 'sdpa',local_files_only=True).to(device).eval()
    model=None
    for k,path in CHECKS.items():
        name=f'step{k}'
        ck=path/'adapter_model.safetensors'
        assert sha(ck)==expected[k] and read(path/'trainer_state.json')['global_step']==k
        if model is None:model=PeftModel.from_pretrained(base,str(path),adapter_name=name,is_trainable=False)
        else:model.load_adapter(str(path),name,is_trainable=False)
        model.set_adapter(name)
        actual=get_peft_model_state_dict(model,adapter_name=name,save_embedding_layers=False)
        saved=load_file(str(ck))
        assert actual.keys()==saved.keys() and all(torch.equal(v.cpu(),saved[n]) for n,v in actual.items())
    assert torch.equal(base.lm_head.weight.cpu(),load(CACHE/'head.pt'))
    return model.eval(),base,expected


def rows(logits):
    lt,*ls=[(v.double()/1.1).log_softmax(-1) for v in logits]
    q=lt.exp()
    ps=[l.exp() for l in ls]
    masks=[q*(lt-l)>.05 for l in ls]
    out={}
    def mass(x,m):return (x*m).sum(-1)
    for step,m in zip((0,100,200),masks):
        out[f'n{step}']=m.sum(-1)
    intersect=masks[1]&masks[2]
    out['intersect_n']=intersect.sum(-1)
    out['intersect_q']=mass(q,intersect)
    out['A100_q']=mass(q,masks[1])
    for anchor,m in zip((0,100),masks):
        for k,p in zip((0,100,200),ps):
            out[f'A{anchor}_p{k}']=mass(p,m)
    for k,m,p in zip((0,100,200),masks,ps):
        u=~m
        qu=mass(q,u)
        b,pu_mass,b0=mass(p,m),mass(p,u),mass(ps[0],m)
        # Safe denominators for empty supports; masked numerators there are zero.
        pu=p*u/torch.where(pu_mass>0,pu_mass,1.)[:,None]
        pa=p*m/torch.where(b>0,b,1.)[:,None]
        cr=qu*b
        cf=qu*(2*b-b0)
        dg=pu-pa
        within=q*u-qu[:,None]*pu
        dr=within+cr[:,None]*dg
        df=within+cf[:,None]*dg
        direct=q*u-qu[:,None]*p
        assert (dr-direct).abs().max()<2e-12
        if k==0:
            out['initial_gradient_error']=(dr-df).abs().amax(-1)
            assert torch.equal(cr,cf) and torch.equal(dr,df)
            continue
        norm=dr.norm(dim=-1)*df.norm(dim=-1)
        out[f'cR{k}']=cr
        out[f'cF{k}']=cf
        out[f'dynamic_b0_{k}']=b0
        out[f'cos{k}']=torch.where(norm>0,((dr*df).sum(-1)/norm).clamp(-1,1),torch.nan)
    return {key:x.cpu().numpy() for key,x in out.items()}


@torch.inference_mode()
def run(lane,lanes,device):
    WORK.mkdir(exist_ok=True)
    manifest=read(HERE.parent/'internalization/inputs.json')['archives']
    archives={}
    for k in range(4):
        p=CACHE/f'rollouts-{k}.pt'
        assert sha(p)==manifest[p.name]
        for idx,s,t,y in load(p):
            assert idx not in archives
            archives[idx]=(s,y)
    assert len(archives)==1500 and sum(len(y) for s,y in archives.values())==1185192
    assert sha(CACHE/'head.pt')==manifest['head.pt']
    model,base,hashes=actors(device)
    if lane==0:
        config=dict(temperature=1.1,cap=.05,rho=.5,lambda_value=1,small_denominator=1e-8,
                    steps=[0,100,200],prefixes=1500,positions=1185192,archives=manifest,adapters=hashes,
                    device=device,forward='BF16',distributions='FP64 log-softmax of BF16 head outputs',
                    teacher='Original fixed 1.7B with solution and thinking prompt, cached teacher hidden states',
                    student='Archived nonthinking question-only prompts; model and LM head reused across snapshots')
        (HERE/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    for idx in sorted(archives)[lane::lanes]:
        dest=WORK/f'{idx}.npz'
        if dest.exists():continue
        prompt,y=archives[idx]
        ids=torch.tensor([prompt+y],device=device)
        h0=load(CACHE/f'features-{idx}.pt')['h'].to(device)
        ht=load(ROOT/f'run/internalization-v1/teacher/{idx}.pt').to(device)
        hs=[ht,h0]
        for k in CHECKS:
            model.set_adapter(f'step{k}')
            hs.append(base.model(ids,attention_mask=torch.ones_like(ids),use_cache=False).last_hidden_state[0,len(prompt)-1:-1])
        assert all(h.shape==h0.shape for h in hs) and len(h0)==len(y)
        pieces=[rows([base.lm_head(h[j:j+16]) for h in hs]) for j in range(0,len(y),16)]
        tmp=dest.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**{key:np.concatenate([p[key] for p in pieces]) for key in pieces[0]})
        tmp.replace(dest)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--lane',type=int,default=0)
    a.add_argument('--lanes',type=int,default=1)
    a.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    v=a.parse_args()
    run(v.lane,v.lanes,v.device)
