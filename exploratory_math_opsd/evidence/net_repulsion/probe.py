"""Freeze the published L1 difference predictor before reading validation gradients."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM
from peft import PeftModel,get_peft_model_state_dict
from safetensors.torch import load_file

HERE=Path(__file__).resolve().parent
import importlib.util

spec=importlib.util.spec_from_file_location('frozen_probe',HERE.parent/'r_finite_probe/probe.py')
source=importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
ROOT=source.ROOT
MODELS=['R@50','R-lambda0@100','R-lambda05@100','R-lambda15@100','R-Finite@200','R-anchor@200','R-switch@200']
CACHE=Path('/mnt/data3/ForkAudit/net-repulsion-rows')
N=1185192


def model_paths(name):
    arm,step=name.split('@')
    checkpoint=ROOT/'run'/arm/f'checkpoint-{step}'
    receipt=ROOT/'run/evaluation'/name/'aime24/1001.receipt.json'
    assert source.read(checkpoint/'trainer_state.json')['global_step']==int(step)
    assert source.sha(checkpoint/'adapter_model.safetensors')==source.read(receipt)['adapter_sha256']
    return checkpoint


def components(lt,lp):
    q,p=lt.exp(),lp.exp()
    a=q*(lt-lp)>.05
    qu=q.masked_fill(a,0).sum(-1,keepdim=True)
    p_u=p.masked_fill(a,0)
    pu=p_u/p_u.sum(-1,keepdim=True)
    gu=q.masked_fill(a,0)-qu*pu
    gg_l1=2*qu.squeeze(-1)*p.masked_fill(~a,0).sum(-1)
    return torch.stack((gu.abs().sum(-1),gg_l1),-1)


@torch.inference_mode()
def run(rank):
    CACHE.mkdir(exist_ok=True)
    cfg=source.read(HERE.parent/'r_finite_probe/config.json')
    data={}
    for name,digest in cfg['archives'].items():
        f=source.CACHE/name
        assert source.sha(f)==digest
        if name.startswith('rollouts'):
            for idx,p,_,y in source.load(f):
                assert idx not in data
                data[idx]=(p,y)
    assert len(data)==1500 and sum(len(y) for p,y in data.values())==N
    base=AutoModelForCausalLM.from_pretrained(ROOT/'models/Qwen3-1.7B',torch_dtype=torch.bfloat16,
            attn_implementation='flash_attention_2',local_files_only=True).to('cuda').eval()
    assert torch.equal(base.lm_head.weight.cpu(),source.load(source.CACHE/'head.pt'))
    actor=None
    for j,m in enumerate(MODELS):
        ck=model_paths(m)
        key=f'a{j}'
        if actor is None:
            actor=PeftModel.from_pretrained(base,str(ck),adapter_name=key,is_trainable=False)
        else:actor.load_adapter(str(ck),adapter_name=key,is_trainable=False)
        actor.set_adapter(key)
        loaded=get_peft_model_state_dict(actor,adapter_name=key,save_embedding_layers=False)
        disk=load_file(str(ck/'adapter_model.safetensors'))
        assert loaded.keys()==disk.keys() and all(torch.equal(v.cpu(),disk[k]) for k,v in loaded.items())
        del loaded,disk
    actor.eval()
    for idx in sorted(data)[rank::4]:
        dest=CACHE/f'{idx}.npz'
        if dest.exists():continue
        p,y=data[idx]
        ids=torch.tensor([p+y],device='cuda')
        teacher=source.load(ROOT/f'run/internalization-v1/teacher/{idx}.pt').to('cuda')
        hidden=[]
        for j in range(len(MODELS)):
            actor.set_adapter(f'a{j}')
            h=base.model(ids,attention_mask=torch.ones_like(ids),use_cache=False).last_hidden_state[0,len(p)-1:-1]
            assert h.shape==teacher.shape and len(h)==len(y)
            hidden.append(h)
        sums=torch.zeros((len(MODELS),2),device='cuda',dtype=torch.float64)
        for i in range(0,len(y),16):
            sl=slice(i,i+16)
            lt=(base.lm_head(teacher[sl]).double()/1.1).log_softmax(-1)
            for j,h in enumerate(hidden):
                lp=(base.lm_head(h[sl]).double()/1.1).log_softmax(-1)
                sums[j]+=components(lt,lp).sum(0)
        assert sums.isfinite().all()
        tmp=dest.with_suffix('.tmp.npz')
        np.savez(tmp,count=len(y),sums=sums.cpu().numpy())
        tmp.replace(dest)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rank',type=int,required=True)
    run(p.parse_args().rank)
