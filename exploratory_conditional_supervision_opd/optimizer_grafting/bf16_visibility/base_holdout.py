"""Confirm the Base interaction on the remaining historical questions."""
import hashlib
import numpy as np
import torch
import sys
from audit import HERE, BASE, inputs, load_net, logp, snapshots, objective, save, json


@torch.inference_mode()
def main(step):
    torch.set_num_threads(4)
    rows=inputs()
    rank=sorted(range(len(rows)),key=lambda i:hashlib.sha256(str(rows[i]['qid']).encode()).digest())
    selected=rank[8:]
    assert len(selected)==24
    teacher=load_net(BASE.parent/'teacher','cpu')
    tq=[logp(teacher,rows[i]) for i in selected]
    del teacher
    model=load_net(BASE,'cpu')
    g,old,a,*_=snapshots(step,'cpu')
    scores={}
    for arm,source in [('old',old),('rounded_old',old),('adam',a),('graft',g)]:
        if step==1 and arm=='rounded_old':continue
        for n,p in model.named_parameters():
            value=source.get_parameter(n)
            rounded=value.bfloat16()
            if arm=='old' and step==1:
                assert torch.equal(rounded.float(),value)
            p.copy_(value if arm=='old' else rounded)
        out=[logp(model,rows[i]) for i in selected]
        if arm=='old':
            pair=[v.topk(16) for v in out]
            adv=[p.double().softmax(1)*(t.gather(1,idx)-p).double() for (p,idx),t in zip(pair,tq)]
        else:
            scores[arm]=np.array([(objective((v.gather(1,idx)-p).double(),b)-b).sum(1).mean().item()
                                  for v,(p,idx),b in zip(out,pair,adv)])
        print('confirmation',arm,flush=True)
    arch=json.loads((HERE.parent/'fusion'/f'step{step}.json').read_text())['arms']
    fp=np.subtract(arch['0.0']['finite'],arch['1.0']['finite'])[selected]
    interaction=scores['graft']-scores['adam']-fp
    first=json.loads((HERE/'forward.json').read_text())[str(step)]['scores']
    initial=np.subtract(first['bf16_graft'],first['bf16_adam'])-np.subtract(first['fp32_graft'],first['fp32_adam'])
    def estimate(v):
        draw=np.random.default_rng(42).integers(len(v),size=(10000,len(v)))
        return dict(mean=v.mean(),ci=np.quantile(v[draw].mean(1),[.025,.975]).tolist())
    if step!=1:
        for k in ('adam','graft'):
            scores[k]-=scores['rounded_old']
    save('base_holdout.json' if step==1 else 'mid_holdout.json',dict(qids=[str(rows[i]['qid']) for i in selected],bf16_adam=scores['adam'].tolist(),
         bf16_graft=scores['graft'].tolist(),fp32_gap=fp.tolist(),interaction24=estimate(interaction),
         interaction32=estimate(np.concatenate([initial,interaction]))))


if __name__=='__main__':
    main(int(sys.argv[1]) if len(sys.argv)>1 else 1)
