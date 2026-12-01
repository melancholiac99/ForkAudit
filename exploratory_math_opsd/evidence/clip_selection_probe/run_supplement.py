"""Read the original BF16 caches. --replay-adapters requests additional adapter forwards."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from peft import get_peft_model_state_dict
from safetensors.torch import load_file
from probe import HERE,STEPS,frozen
from supplement import compute

WORK=Path('/mnt/data3/ForkAudit/fork-branched-opd/clip-selection-tmp')
@torch.inference_mode()
def run(lane,replay,align_fixed=False):
    manifest=frozen.read(HERE/f'inputs-{lane}.json')
    ref=manifest['reference']
    cache={}
    for name,digest in ref['archives'].items():
        path=frozen.CACHE/name
        assert frozen.sha(path)==digest
        if name.startswith('rollouts'):
            for idx,p,_,y in frozen.load(path):cache[idx]=(p,y)
    head=frozen.load(frozen.CACHE/'head.pt').cuda()
    actor=base=None
    if replay:
        actor,base,verified=frozen.actors('cuda')
        for step in (25,50,75):
            path=frozen.ROOT/f'run/R/checkpoint-{step}'
            ck=path/'adapter_model.safetensors'
            assert frozen.sha(ck)==ref['adapters'][str(step)]
            actor.load_adapter(str(path),adapter_name=f'step{step}',is_trainable=False)
            actual=get_peft_model_state_dict(actor,adapter_name=f'step{step}',save_embedding_layers=False)
            saved=load_file(str(ck))
            assert actual.keys()==saved.keys() and all(torch.equal(v.cpu(),saved[key]) for key,v in actual.items())
    WORK.mkdir(parents=True,exist_ok=True)
    for idx in ref['questions'][lane::4]:
        if align_fixed and idx not in json.loads((WORK/'changed.json').read_text()): continue
        fixed_path=WORK/f'fixed-{idx}.npy'
        old=torch.as_tensor(np.load(fixed_path),device='cuda') if fixed_path.exists() else None
        paths=[frozen.CACHE/f'features-{idx}.pt',frozen.ROOT/f'run/internalization-v1/teacher/{idx}.pt']
        assert [frozen.sha(p) for p in paths]==manifest['hidden_file_sha256'][str(idx)]
        h0=frozen.load(paths[0])['h'].cuda()
        ht=frozen.load(paths[1]).cuda()
        p,y=cache[idx]
        ids=torch.tensor([p+y],device='cuda')
        for step in (STEPS[1:] if replay else (0,)):
            if step:
                actor.set_adapter(f'step{step}')
                h=base.model(ids,attention_mask=torch.ones_like(ids),use_cache=False).last_hidden_state[0,len(p)-1:-1]
            else:h=h0
            chunks=[]; error=0.
            for j in range(0,len(y),24):
                def lp(hh):
                    return (torch.nn.functional.linear(hh[j:j+24],head).double()/1.1).log_softmax(-1)
                lq,l0=lp(ht),lp(h0)
                mask=lq.exp()*(lq-l0)>.05
                if old is not None:
                    selected=old[(old[:,0]>=j)&(old[:,0]<j+24)].long()
                    mask.zero_()
                    mask[selected[:,0]-j,selected[:,1]]=True
                fields,v,e=compute(lq,l0 if not step else lp(h),mask)
                chunks.append(v);error=max(error,e)
            np.savez_compressed(WORK/f's{step}-q{idx}.npz',fields=fields,values=np.concatenate(chunks),error=error)
        print(idx,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--lane',type=int,required=True)
    p.add_argument('--replay-adapters',action='store_true')
    p.add_argument('--align-fixed',action='store_true')
    a=p.parse_args()
    run(a.lane,a.replay_adapters,a.align_fixed)
