"""True LoRA loss gradients, using the same archived eight microbatches per update."""
import json
import math
import sys
from pathlib import Path

import torch
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM
from torch.utils.checkpoint import checkpoint

from train import HERE,ROOT,WORK,save,sha
from objective import T

BINS=('Q=1','[.75,1)','[.5,.75)','[.25,.5)','[0,.25)')


def components(student, teacher, with_bins):
    lp=(student.float()/T).log_softmax(-1)
    with torch.no_grad():
        lq=(teacher.float()/T).log_softmax(-1)
        q=lq.exp(); p=lp.detach().exp()
        mask=q*(lq-lp.detach())>.05
        Q=lq.masked_fill(mask,-torch.inf).logsumexp(-1).exp()
        bins=torch.where(~mask.any(-1),0,torch.where(Q>=.75,1,torch.where(Q>=.5,2,torch.where(Q>=.25,3,4))))
        removed=q.masked_fill(~mask,0.)
        d_removed=removed-removed.sum(-1,keepdim=True)*p
        d_full=q-p
        stats=torch.stack([torch.stack([v[bins==i].sum() for v in
            (torch.ones_like(Q),d_full.abs().sum(-1),d_full.norm(dim=-1),d_removed.abs().sum(-1),d_removed.norm(dim=-1))]) for i in range(5)])
    terms=q*(lq-lp)
    full=terms.sum(-1)
    vals=[full.sum(),terms.masked_fill(mask,0.).sum(),terms.masked_fill(~mask,0.).sum()]
    if with_bins:
        vals.extend((full*(bins==i)).sum() for i in range(5))
    return torch.stack(vals),stats


def describe(grads,with_bins):
    # Sum in FP64 for the global and per-layer Gram matrices.
    count=len(grads)
    total=torch.zeros(count,count,dtype=torch.float64)
    layers={}
    for name in grads[0]:
        layer=name.split('.lora_')[0]
        vectors=torch.stack([g[name].flatten() for g in grads]).double()
        dot=(vectors@vectors.T).cpu()
        layers[layer]=layers.get(layer,0)+dot
        total+=dot
    def metrics(gram):
        norms=gram.diag().clamp_min(0).sqrt()
        def cos(i,j):
            den=norms[i]*norms[j]
            return (gram[i,j]/den).clamp(-1,1).item() if den>0 else None
        resid=gram[0,0]+gram[1,1]+gram[2,2]-2*gram[0,1]-2*gram[0,2]+2*gram[1,2]
        result=dict(full=norms[0].item(),retained=norms[1].item(),removed=norms[2].item(),
                    removed_to_retained=(norms[2]/norms[1]).item() if norms[1]>0 else None,
                    retained_removed_cosine=cos(1,2),full_retained_cosine=cos(0,1),
                    identity_absolute_error=resid.clamp_min(0).sqrt().item(),
                    identity_relative_error=(resid.clamp_min(0).sqrt()/norms[0]).item() if norms[0]>0 else None)
        if with_bins:
            result['bins']={b:dict(norm=norms[i].item(),signed_projection=(gram[i,0]/gram[0,0]).item() if gram[0,0]>0 else None)
                            for i,b in enumerate(BINS,3)}
        return result
    return dict(global_metrics=metrics(total),layers={k:metrics(v) for k,v in layers.items()})


def run(state):
    path=WORK/'R-WeightOnly/initial_adapter' if state=='Base' else ROOT/'run/R/checkpoint-100'
    base=AutoModelForCausalLM.from_pretrained(ROOT/'models/Qwen3-1.7B',torch_dtype=torch.bfloat16,
                                              attn_implementation='flash_attention_2',local_files_only=True).cuda()
    actor=PeftModel.from_pretrained(base,path,is_trainable=True).train()
    for module in actor.modules():
        if isinstance(module,torch.nn.Dropout):module.p=0.
    actor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    saved=load_file(str(path/'adapter_model.safetensors'))
    actual=get_peft_model_state_dict(actor,save_embedding_layers=False)
    assert saved.keys()==actual.keys() and all(torch.equal(v.cpu(),saved[k]) for k,v in actual.items())
    if state=='Base':
        assert all(not v.count_nonzero() for k,v in saved.items() if '.lora_B.' in k)
    else:
        assert sha(path/'adapter_model.safetensors')==json.loads((ROOT/'run/R/complete.json').read_text())['adapter_sha256']
    params={k:v for k,v in actor.named_parameters() if v.requires_grad}
    assert params and all('lora_' in k for k in params)
    for step in range(1,6):
        dest=WORK/f'audit-{state}-{step}.json'
        if dest.exists(): continue
        with_bins=step==1
        grads=[{k:torch.zeros_like(v,dtype=torch.float32) for k,v in params.items()} for _ in range(8 if with_bins else 3)]
        counts=torch.zeros(5,5,device='cuda',dtype=torch.float64)
        inputs={}
        for rank in range(2):
            for micro in range(4):
                file=WORK/'R-WeightOnly/audit_inputs'/f'{step:03}-{rank}-{micro}.pt'
                inputs[file.name]=sha(file)
                batch=torch.load(file,map_location='cuda',weights_only=True)
                st,tt=(batch[r+'_prompt_length'] for r in ('student','teacher'))
                valid=batch['labels'][:,st:]!=-100
                def kw(r):
                    return dict(input_ids=batch[r+'_input_ids'],attention_mask=batch[r+'_attention_mask'],use_cache=False)
                with torch.no_grad(),actor.disable_adapter():
                    th=base.model(**kw('teacher')).last_hidden_state[:,tt-1:-1][valid]
                sh=base.model(**kw('student')).last_hidden_state[:,st-1:-1][valid]
                def block(s,t):
                    with torch.no_grad(): teacher=base.lm_head(t)
                    return components(base.lm_head(s),teacher,with_bins)
                total=0
                for s,t in zip(sh.split(32),th.split(32)):
                    val,stats=checkpoint(block,s,t,use_reentrant=False)
                    total=total+val
                    counts+=stats.detach()
                total=total/(len(sh)*8)
                for i,buf in enumerate(grads):
                    gradient=torch.autograd.grad(total[i],list(params.values()),retain_graph=i+1<len(grads))
                    for k,v in zip(params,gradient):buf[k].add_(v.detach())
                del sh,th,total,val,gradient
        res=describe(grads,with_bins)
        assert math.isfinite(res['global_metrics']['identity_relative_error'])
        # BF16 activation VJPs round separately for each backward; retain residuals.
        if res['global_metrics']['identity_relative_error']>.02:
            raise ArithmeticError(('LoRA gradient additivity outside BF16 audit tolerance',state,step,res['global_metrics']))
        save(dest,dict(state=state,batch=step,input_sha256=inputs,adapter_sha256=sha(path/'adapter_model.safetensors'),
                       logit_columns=['positions','full_L1','full_L2','removed_L1','removed_L2'],
                       buckets={b:v for b,v in zip(BINS,counts.tolist())},**res))
if __name__=='__main__':run(sys.argv[1])
