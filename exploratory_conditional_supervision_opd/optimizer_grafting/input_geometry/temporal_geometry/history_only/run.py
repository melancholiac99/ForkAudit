import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'fixed_state'))
from run_fixed import BASE, HEAD, feedback, inverse, measure, panels, snapshots, source, trajectories
from history_control import history_shift, contrasts


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    bank,held=panels(25)
    w=snapshots(25,'cpu')[0].get_parameter(HEAD)
    with safe_open(str(BASE.parent/'teacher/model.safetensors'),framework='pt') as f:
        teacher=f.get_tensor(HEAD).float()
    donors=trajectories(25)
    ids=bank['chosen']
    assert len({tuple(donors[i][0]) for i in ids})==len(ids)==16
    ends=np.cumsum([len(donors[i][1]) for i in ids])
    group=torch.as_tensor(np.searchsorted(ends,bank['indices'],side='right')%4)
    x,y=bank['student'][:4096],bank['teacher'][:4096]
    batches=[source(x[group==i],y[group==i],w,teacher) for i in range(4)]
    ref=json.loads((HERE.parents[1]/'kl_followup/comparison26.json').read_text())
    target=ref['panels']['independent']['target']
    cache=[]
    pos=0
    for n in held['lengths']:
        a=held['student'][pos:pos+n]
        cache.append((a,*feedback(a,held['teacher'][pos:pos+n],w,teacher)))
        pos+=n
    result=dict(counts=group.bincount().tolist(),donor_ids=ids,qids=held['qids'],target=target,orders={})
    for label,seq in [('forward',batches),('reverse',batches[::-1])]:
        grads,grams=zip(*seq)
        inv=[inverse(c) for c in grams]
        weights=[.9**j for j in (3,2,1,0)]
        current=grads[-1]@inv[-1]
        m=sum(g*a for g,a in zip(grads,weights))
        arms={}
        for name in ('current','history_current','paired','shift_plus','shift_minus','joint'):
            if name=='current': d=current
            elif name=='history_current': d=m@inv[-1]
            elif name=='paired':
                d=current.clone()
                for g,b,a in zip(grads[:-1],inv[:-1],weights[:-1]): d.addmm_(g,b,alpha=a)
            elif name=='joint': d=m@inverse(sum(a*b for a,b in zip(weights,grams))/sum(weights))
            else: d=history_shift(current,inv[:-1],grads.__getitem__,.9,1 if name=='shift_plus' else -1)
            arms[name]=measure(cache,d,target)
            assert abs(np.mean(arms[name]['observations'],axis=0)[1]-target)<=max(1e-13,1.01e-6*target)
            print(label,name,arms[name]['gain'],flush=True)
            del d
        result['orders'][label]=dict(arms=arms,paired_minus=contrasts(arms,'paired','current','joint'))
    (HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
