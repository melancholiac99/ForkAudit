"""Cross-fit actual, length-matched one-step updates, holding query support fixed."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM

from snapshot import BASE, HERE, ROOT, WORK, snapshots
from selection import fit, value
sys.path.insert(0,str(HERE.parent/'fusion'))
from experiment import inputs, objective, dump

def load_net(path,device):
    return AutoModelForCausalLM.from_pretrained(path,dtype=torch.float32,attn_implementation='sdpa').eval().to(device)

def logp(model,row):
    q=len(row['answer'])
    ids=torch.tensor(row['prompt']+row['answer'].tolist(),device=model.device)[None]
    return model(ids,use_cache=False,logits_to_keep=q+1).logits[0,:-1].log_softmax(-1)

@torch.inference_mode()
def current_rows(model,rows,step):
    path=HERE/f'current{step}.json'
    if not path.exists():
        answers={}
        for row in rows:
            gen=torch.Generator(device=model.device).manual_seed(20261209+int(row['qid']))
            tokens=torch.tensor(row['prompt'],device=model.device)[None]
            kv=None
            answer=[]
            for _ in range(64):
                out=model(tokens,past_key_values=kv,use_cache=True,logits_to_keep=1)
                kv=out.past_key_values
                tokens=torch.multinomial(out.logits[:,-1].softmax(-1),1,generator=gen)
                answer.append(tokens.item())
                if answer[-1]==model.config.eos_token_id: break
            answers[str(row['qid'])]=answer
        dump(path,answers)
    answers=json.loads(path.read_text())
    assert set(answers)=={str(r['qid']) for r in rows}
    return [dict(r,answer=torch.tensor(answers[str(r['qid'])])) for r in rows]

def run(step,kind,device):
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(6 if device=='cpu' else 1)
    ss=snapshots(step,device)
    graft,old,adam,mom,var=ss
    meta=json.loads((ROOT/'formal/snapshots'/str(step)/'0.json').read_text())
    b1,b2=meta['betas']; lr,wd,eps=meta['lr'],meta['wd'],meta['eps']
    model=load_net(BASE,device)
    params=dict(model.named_parameters())
    def reset():
        with torch.no_grad():
            for n,p in params.items():p.copy_(old.get_parameter(n))
    reset()
    rows=inputs()
    if kind=='current':rows=current_rows(model,rows,step)
    ids=[str(r['qid']) for r in rows]
    order=sorted(range(len(rows)),key=lambda i: hashlib.sha256(('block-transfer-v1:'+ids[i]).encode()).digest())
    halves=[order[:16],order[16:]]
    teacher=load_net(BASE.parent/'teacher',device)
    panel=[]
    with torch.no_grad():
        for row in rows:
            p,idx=logp(model,row).topk(16)
            q=logp(teacher,row).gather(1,idx)
            panel.append((p,idx,p.double().softmax(1)*(q-p).double()))
    del teacher
    def directions(n):
        m=mom.get_parameter(n).to(device)
        a=(m/(1-b1**step))/(var.get_parameter(n).to(device).sqrt()/(1-b2**step)**.5+eps)
        norm=lambda v:v.norm(dtype=torch.float64).item()
        alen,mlen=norm(a),norm(m)
        if alen==0:return m*0,a,0.
        return -m/mlen,-a/alen,lr*alen
    def dot(a,b):
        return sum(torch.dot(x.double(),y.double()).item() for x,y in zip(a.reshape(-1).split(1<<21),b.reshape(-1).split(1<<21)))
    folds=[]
    for f,source in enumerate(halves):
        target=halves[1-f]
        reset()
        for i in source:
            _,idx,a=panel[i]
            (logp(model,rows[i]).gather(1,idx).double()*a).sum(1).mean().div(len(source)).backward()
        stats=[]
        with torch.no_grad():
            for n,p in params.items():
                g=p.grad
                dg,da,r=directions(n)
                stats.append([r*dot(g,dg),r*dot(g,da),dot(dg,da),r*g.norm(dtype=torch.float64).item()])
                p.grad=None
            del dg,da,g
            local,shared,ceilings=fit(stats)
            arms={}
            for arm,alphas in [('graft',np.zeros(len(params))),('global',np.full(len(params),shared)),('block',local)]:
                motion=0.; mismatch=0.
                for (n,p),alpha in zip(params.items(),alphas):
                    prior=old.get_parameter(n).to(device)
                    if alpha==0:p.copy_(graft.get_parameter(n))
                    elif alpha==1:p.copy_(adam.get_parameter(n))
                    else:
                        dg,da,r=directions(n)
                        p.copy_(prior*(1-lr*wd))
                        if r:
                            v=dg.mul(1-alpha).add_(da,alpha=alpha)
                            v.div_(v.norm(dtype=torch.float64).item())
                            mismatch=max(mismatch,abs(v.norm(dtype=torch.float64).item()-1))
                            p.add_(v,alpha=r)
                    motion+=((p-prior).norm(dtype=torch.float64).item())**2
                assert mismatch<1e-5
                gains=[]
                for i in target:
                    p0,idx,a=panel[i]
                    shift=(logp(model,rows[i]).gather(1,idx)-p0).double()
                    gains.append((objective(shift,a)-a).sum(1).mean().item())
                arms[arm]=dict(finite=gains,norm=motion**.5,max_mix_norm_error=mismatch)
            if kind=='fixed':
                ref=json.loads((HERE.parent/'fusion'/f'step{step}.json').read_text())['arms']['0.0']
                np.testing.assert_allclose(arms['graft']['finite'],np.array(ref['finite'])[target],atol=2e-5,rtol=1e-3)
            folds.append(dict(source=[ids[i] for i in source],target=[ids[i] for i in target],stats=stats,
                              block_alpha=local.tolist(),shared_alpha=shared,ceilings=ceilings,arms=arms))
            print(step,kind,'completed fold',f,flush=True)
    for f,fold in enumerate(folds):
        a,b,c,_=np.array(folds[1-f]['stats']).T
        fold['held_slopes']={k:float(value(a,b,c.clip(0,1),np.array(alpha)).sum())
                             for k,alpha in [('graft',0.),('global',fold['shared_alpha']),('block',fold['block_alpha'])]}
    dump(HERE/f'step{step}-{kind}.json',dict(step=step,kind=kind,device=device,blocks=list(params),folds=folds))

if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2],sys.argv[3])
