"""Identical unprivileged prefix probe and adapter-loading checks."""
import json
import sys
import torch
from transformers import AutoModelForCausalLM
from peft import PeftModel,get_peft_model_state_dict
from safetensors.torch import load_file
from train import HERE,ROOT,ARMS
from objective import metrics,NAMES
sys.path.insert(0,str(HERE.parents[1]))
from launch import sha,save

@torch.inference_mode()
def run():
    cfg=json.loads((HERE.parent/'opd_dpc_probe/config.json').read_text())
    def model(path):
        return AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,attn_implementation='sdpa',
                                                    device_map={'':'cuda:0'},local_files_only=True).eval()
    base=model(ROOT/'models/Qwen3-1.7B')
    teacher=model('/mnt/data3/ForkAudit/models/Qwen3-8B')
    eos=json.loads((ROOT/'models/Qwen3-1.7B/generation_config.json').read_text())['eos_token_id']
    data={}
    for name,digest in cfg['archives'].items():
        archive=ROOT/'run/P-projector'/name
        assert sha(archive)==digest
        for i,p,_,y in torch.load(archive,weights_only=True):
            if i in cfg['ids']: data[i]=(p,y)
    assert len(data)==100
    results=json.loads((HERE.parent/'ordinary_opd/fixed_probe.json').read_text())
    for name in [f'{a}@{k}' for a in ARMS for k in (100,200)]:
        ck_hash=None
        if name=='B': actor=base
        else:
            arm,k=name.split('@')
            path=ROOT/f'run/{arm}/checkpoint-{k}'
            ck=path/'adapter_model.safetensors'
            ck_hash=sha(ck)
            wrapped=PeftModel.from_pretrained(model(ROOT/'models/Qwen3-1.7B'),path).eval()
            actual=get_peft_model_state_dict(wrapped,save_embedding_layers=False)
            stored=load_file(str(ck))
            assert set(actual)==set(stored) and all(torch.equal(actual[key].cpu(),v) for key,v in stored.items())
            actor=wrapped.get_base_model()
        sums=torch.zeros(len(NAMES),device='cuda',dtype=torch.float64)
        count=0
        for idx in cfg['ids']:
            p,y=data[idx]
            tokens=torch.tensor([p+y],device='cuda')
            def hidden(m):return m.model(tokens,use_cache=False).last_hidden_state[0,len(p)-1:-1]
            bh,th=hidden(base),hidden(teacher)
            ah=bh if name=='B' else hidden(actor)
            for j in range(0,len(y),32):
                sl=slice(j,j+32)
                sums+=metrics(actor.lm_head(ah[sl]),teacher.lm_head(th[sl]),base.lm_head(bh[sl]),eos)
            count+=len(y)
        assert count==76525
        results[name]=dict(positions=count,adapter_sha256=ck_hash,**dict(zip(NAMES,(sums/count).tolist())))
        if name!='B':del wrapped,actual,stored,actor
        save(HERE/'fixed_probe.json',results)

if __name__=='__main__':run()
