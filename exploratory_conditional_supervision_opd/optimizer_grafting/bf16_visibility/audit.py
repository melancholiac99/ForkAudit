"""CPU-only weight-rounding intervention on validated first-generation snapshots."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'block_transfer'))
from measure import load_net, logp, snapshots, BASE, inputs, objective


def save(name,data):
    (HERE/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def components(old,new):
    before=old.bfloat16().float()
    after=new.bfloat16().float()
    delta=new-old
    visible=after!=before
    served=after-before
    energy=delta.double().square()
    return np.array([len(old),int((delta!=0).sum()),int(visible.sum()),float(energy.sum()),
                     float((energy*visible).sum()),float((served.double()*delta).sum()),
                     float(served.double().square().sum())])


def weight_audit():
    names=json.loads((HERE.parent/'block_transfer/step1-fixed.json').read_text())['blocks']
    result={}
    for step in (1,5,10,25,50):
        graft,old,adam,*_=snapshots(step,'cpu')
        blocks={}
        for n in names:
            parts=[s.get_parameter(n).view(-1).split(1<<20) for s in (old,adam,graft)]
            total=np.zeros((2,7))
            for x,a,g in zip(*parts,strict=True):
                total+=np.stack([components(x,a),components(x,g)])
            blocks[n]=total.tolist()
        result[step]=dict(blocks=blocks,total=np.sum(list(blocks.values()),axis=0).tolist())
        print('weights',step,flush=True)
    save('weights.json',result)


@torch.inference_mode()
def forward_audit():
    pool=inputs()
    pick=sorted(range(len(pool)),key=lambda i:hashlib.sha256(str(pool[i]['qid']).encode()).digest())[:8]
    rows=[pool[i] for i in pick]
    model=load_net(BASE.parent/'teacher','cpu')
    teacher=[logp(model,r) for r in rows]
    del model
    model=load_net(BASE,'cpu')
    result={}
    for step in (1,25):
        graft,old,adam,*_=snapshots(step,'cpu')
        arm_scores={}
        for precision in ('fp32','bf16'):
            for name,source in [('old',old),('adam',adam),('graft',graft)]:
                for n,p in model.named_parameters():
                    value=source.get_parameter(n)
                    p.copy_(value if precision=='fp32' else value.bfloat16())
                act=[logp(model,r) for r in rows]
                if precision=='fp32' and name=='old':
                    pair=[v.topk(16) for v in act]
                    adv=[p.double().softmax(1)*(t.gather(1,idx)-p).double()
                         for (p,idx),t in zip(pair,teacher)]
                values=[]
                for v,(p,idx),a in zip(act,pair,adv):
                    shift=(v.gather(1,idx)-p).double()
                    values.append((objective(shift,a)-a).sum(1).mean().item())
                arm_scores[precision+'_'+name]=np.array(values)
                del act
            print('forward',step,precision,flush=True)
        derived={}
        for prec in ('bf16','fp32'):
            for name in ('adam','graft'):
                derived[prec+'_'+name]=arm_scores[prec+'_'+name]-arm_scores[prec+'_old']
            derived[prec+'_gap']=derived[prec+'_graft']-derived[prec+'_adam']
        derived['interaction']=derived['bf16_gap']-derived['fp32_gap']
        draw=np.random.default_rng(42).integers(len(rows),size=(10000,len(rows)))
        ref=json.loads((HERE.parent/'fusion'/f'step{step}.json').read_text())['arms']
        errors={}
        for key,k in [('adam','1.0'),('graft','0.0')]:
            errors[key]=float(np.max(np.abs(derived['fp32_'+key]-np.array(ref[k]['finite'])[pick])))
        assert max(errors.values()) < 3e-5, errors
        result[step]=dict(qids=[str(r['qid']) for r in rows],fp32_archive_max_error=errors,
              scores={k:v.tolist() for k,v in arm_scores.items()},
              estimates={k:dict(mean=v.mean(),ci=np.quantile(v[draw].mean(1),[.025,.975]).tolist()) for k,v in derived.items()})
        save('forward.json',result)


if __name__=='__main__':
    torch.set_num_threads(4)
    {'weights':weight_audit,'forward':forward_audit}[sys.argv[1]]()
