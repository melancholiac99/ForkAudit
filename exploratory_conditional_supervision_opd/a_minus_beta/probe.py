"""Post-update prediction changes on common training-domain prefixes."""
import hashlib,json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from evaluate import merge,EXPORT
from train import HERE,VOL,BASE

@torch.inference_mode()
def main():
    path=VOL/'conditional-feedback/diagnostic.pt'
    rows=torch.load(path,map_location='cpu')
    old=Path('/dev/shm/a-minus-beta-historical-A')
    merge(VOL/'short-prefix-opd/baseline-2048/checkpoints/global_step_50/actor',old)
    models={'Base':BASE/'student','teacher':BASE/'teacher','A':old,
            'F':Path('/mnt/data3/ForkAudit/functional-only-export50'),'R':EXPORT}
    support=[];scores={}
    for arm,folder in models.items():
        model=AutoModelForCausalLM.from_pretrained(folder,dtype=torch.bfloat16,attn_implementation='sdpa').eval().cuda()
        parts=[]
        for i,row in enumerate(rows):
            y=row['answer'].tolist()
            seq=torch.tensor([row['prompt']+y],device='cuda')
            z=model(seq,use_cache=False,logits_to_keep=len(y)+1).logits[0,:-1].float()
            if arm=='Base':support.append(z.topk(16).indices.cpu())
            parts.append(z.gather(-1,support[i].to(z.device)).cpu().double())
        scores[arm]=torch.cat(parts)
        del model,z
        torch.cuda.empty_cache()
    teacher=scores['teacher'].argmax(-1)
    pos=torch.arange(len(teacher))
    result={}
    for group,mask in [('agree',teacher==0),('conflict',teacher!=0)]:
        comparison=torch.where(teacher==0,1,0)
        def values(z):
            lp=z.log_softmax(-1)
            return torch.stack((z[pos,teacher]-z[pos,comparison],-(lp.exp()*lp).sum(-1)),dim=1)[mask]
        ref=values(scores['A'])-values(scores['Base'])
        dest=result[group]={'positions':int(mask.sum())}
        for arm in ('A','F','R'):
            delta=values(scores[arm])-values(scores['Base'])
            dest[arm]={key:dict(mean=delta[:,i].mean().item(),rel_error_to_A=((delta[:,i]-ref[:,i]).norm()/ref[:,i].norm()).item())
                       for i,key in enumerate(('margin_change','entropy_change'))}
    (HERE/'probe.json').write_text(json.dumps(dict(results=result,input_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),indent=2))
if __name__=='__main__':main()
