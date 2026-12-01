"""Re-use the original 100 archived prefixes, teacher, content mask and checkpoint checks."""
import json
import sys
import numpy as np
import torch
from peft import PeftModel,get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM
from train import HERE,ROOT,WORK,save,sha
from monitoring import ARMS
from objective import T

@torch.inference_mode()
def run(lane):
    arm=ARMS[lane//2];step=(100,200)[lane%2]
    name=f'{arm}@{step}'
    ref=json.loads((HERE.parent/'orthogonality_probe/inputs.json').read_text())
    cache=ROOT/'run/P-projector'
    samples={}
    for file,digest in ref['archives'].items():
        assert sha(cache/file)==digest
        if file.startswith('rollouts'):
            for i,p,t,y in torch.load(cache/file,weights_only=True):samples[i]=(p,y)
    assert ref['questions']==sorted(samples)[:100]
    path=WORK/arm/f'checkpoint-{step}'
    ck=path/'adapter_model.safetensors'
    assert sha(ck)==json.loads((WORK/arm/'trained.json').read_text())['adapters'][str(step)]
    model=AutoModelForCausalLM.from_pretrained(ROOT/'models/Qwen3-1.7B',torch_dtype=torch.bfloat16,
            attn_implementation='flash_attention_2',local_files_only=True).cuda().eval()
    actor=PeftModel.from_pretrained(model,path).eval()
    actual=get_peft_model_state_dict(actor,save_embedding_layers=False);saved=load_file(str(ck))
    assert actual.keys()==saved.keys() and all(torch.equal(v.cpu(),saved[k]) for k,v in actual.items())
    threshold=json.loads((HERE.parent/'stop_decomposition/results.json').read_text())['content_u80']
    totals={k:np.zeros(7) for k in ('all','content')}
    manifests={}
    for idx in ref['questions']:
        p,y=samples[idx]
        tokens=torch.tensor([p+y],device='cuda')
        h=model.model(tokens,attention_mask=torch.ones_like(tokens),use_cache=False).last_hidden_state[0,len(p)-1:-1]
        folder=ROOT/'run/internalization-v1/teacher'
        teacher=folder/f'{idx}.pt';mfile=ROOT/f'run/stop-decomposition-v1/{idx}.npz'
        manifests[idx]=[sha(teacher),sha(mfile)]
        ht=torch.load(teacher,weights_only=True,map_location='cuda')
        with np.load(mfile) as m:content=torch.tensor((m['p']<.01)&(m['u']>=threshold),device='cuda')
        assert len(ht)==len(h)==len(content)==len(y)
        sums={k:torch.zeros(7,device='cuda',dtype=torch.float64) for k in totals}
        for j in range(0,len(y),8):
            lp,lq=[(model.lm_head(v[j:j+8]).double()/T).log_softmax(-1) for v in (h,ht)]
            p0,q=lp.exp(),lq.exp();delta=lq-lp;kl=q*delta;a=kl>.05;near=a&(delta<np.log(2))
            Q=(q*~a).sum(-1)
            rows=torch.stack((torch.ones_like(Q),-(p0*lp).sum(-1),kl.sum(-1),p0.square().sum(-1),Q*(p0*near).sum(-1),Q*(p0*(a&~near)).sum(-1),(lp.argmax(-1)==lq.argmax(-1)).double()),1)
            sums['all']+=rows.sum(0);sums['content']+=rows[content[j:j+8]].sum(0)
        for k in totals:totals[k]+=sums[k].cpu().numpy()
    assert totals['all'][0]==84647
    table={}
    for k,(n,e,kl,c,near,far,agree) in totals.items():
        table[k]=dict(positions=int(n),entropy=e/n,teacher_top1_agreement=agree/n,teacher_KL=kl/n,concentration=c/n,W_N=near,W_F=far,near_share=near/(near+far))
    save(WORK/f'probe-{name}.json',dict(metrics=table,adapter=sha(ck),inputs=manifests))
if __name__=='__main__':run(int(sys.argv[1]))
