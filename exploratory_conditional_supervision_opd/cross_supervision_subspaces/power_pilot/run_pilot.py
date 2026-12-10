import json,sys
from pathlib import Path
import numpy as np
import torch
from calibrate import HERE,transform
sys.path.insert(0,str(HERE.parent))
from evaluate import BASE,CACHE,Weights,AutoTokenizer,load_model,prepare_panel,behavior,assign
from benchmark import graders,questions,INSTRUCTION
sys.path.insert(0,str(HERE.parent/'long_budget'))
from batch_decode import decode_batch

@torch.inference_mode()
def run(arm):
    torch.set_float32_matmul_precision('highest')
    weights=Weights(['B','A'])
    model=load_model('Base')
    g=json.loads((HERE/'calibration.json').read_text())['gamma'][arm]
    if arm=='original':
        norm=assign(model,weights,'oracle')
    else:
        sq=0.
        for name,p in model.named_parameters():
            if p.ndim!=2:continue
            f=torch.load(CACHE/'rows'/(name+'.pt'),mmap=True)
            u,v=(q[:,:16].cuda() for q in f['axes64'])
            s=f['plain'][:16].double().numpy()
            a=torch.tensor(transform(s,g),device='cuda',dtype=p.dtype)
            b=weights.get('B',name).cuda().float()
            p.copy_(b+(u*a)@v.T)
            sq+=sum(float(x.double().square().sum()) for x in (p-b).reshape(-1).split(1<<20))
        norm=sq**.5
    old=json.loads((HERE.parent/'panel.json').read_text())['oracle']
    assert abs(norm-old['norm'])<2e-5
    scores,_=behavior(model,prepare_panel())
    data=questions('math500')
    ids=json.loads((HERE.parent/'long_budget/manifest.json').read_text())['ids'][:8]
    tok=AutoTokenizer.from_pretrained(BASE)
    prompts=[tok.apply_chat_template([dict(role='user',content=data[i]['problem']+'\n\n'+INSTRUCTION)],add_generation_prompt=True) for i in ids]
    extract,grade=graders()
    rows=[]
    for i,tokens in zip(ids,decode_batch(model,tok,prompts,4096),strict=True):
        ans=extract(tok.decode(tokens,skip_special_tokens=True))
        rows.append(dict(id=i,length=len(tokens),answer=ans,correct=bool(ans and grade(ans,str(data[i]['answer'])))))
    (HERE/(arm+'.json')).write_text(json.dumps(dict(norm=norm,panel=scores,rows=rows),allow_nan=False))
if __name__=='__main__':run(sys.argv[1])
