"""On common Base prefixes: full-vocabulary entropy, KL(student || Base), frozen A gain."""
import json
from pathlib import Path
import sys
import torch
from transformers import AutoModelForCausalLM
from extract import ROOT,HERE

sys.path.insert(0,str(HERE.parents[1]))
from train import BASE
def load(path):
    return AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.float32,attn_implementation='sdpa').cuda().eval()
def hidden(net, row):
    ids=torch.tensor([row['prompt']+row['answer']],device='cuda')
    return net.model(ids,use_cache=False).last_hidden_state[0,len(row['prompt'])-1:-1]
@torch.inference_mode()
def main():
    base,teacher=load(BASE/'student'),load(BASE/'teacher')
    panel=json.loads((ROOT/'8192/panel.json').read_text())
    assert len({r['qid'] for r in panel})==32
    for arm,folder in [('adam','adam25'),('graft','graft50')]:
        for step in (25,50):
            out=HERE/f'fixed-{arm}-{step}.json'
            if out.exists(): continue
            net=load(ROOT/folder/'export'/str(step))
            rows=[]
            for r in panel:
                sums=torch.zeros(4,dtype=torch.float64,device='cuda')
                hs=[hidden(m,r) for m in [base,teacher,net]]
                for chunks in zip(*(h.split(32) for h in hs),strict=True):
                    a,b,c=[m.lm_head(h).log_softmax(-1) for m,h in zip([base,teacher,net],chunks)]
                    old,idx=a.topk(16); adv=old.double().softmax(-1)*(b.gather(1,idx)-old).double()
                    ratio=(c.gather(1,idx)-old).double().clamp(-20,20).exp()
                    obj=torch.minimum(adv*ratio,adv*ratio.clamp(.8,1.2))
                    obj=torch.where(adv<0,torch.maximum(3*adv,obj),obj)
                    cp=c.exp()
                    for j,v in enumerate([-(a.exp()*a),-(cp*c),cp*(c-a),obj-adv]):
                        sums[j]+=v.sum(dtype=torch.float64)
                rows.append(dict(qid=r['qid'],tokens=len(r['answer']),**dict(zip(
                    ['base_entropy_sum','entropy_sum','kl_to_base_sum','frozen_A_gain_sum'],sums.tolist()))))
            del net
            assert all(torch.isfinite(torch.tensor(list(v.values())[2:])).all() for v in rows)
            tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(rows));tmp.replace(out)
if __name__=='__main__': main()
