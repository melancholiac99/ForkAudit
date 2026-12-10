import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
WORK = Path('/mnt/data5/ForkAudit/input-geometry')
sys.path.insert(0,str(HERE.parent/'block_transfer'))
from measure import BASE, ROOT, load_net, snapshots

SOURCE = Path('/mnt/data4/ForkAudit/sparse-preference-v1/frozen/base')
DELAY = WORK.parent/'delayed-feedback'
HEAD = 'lm_head.weight'

def trajectories(step):
    if step==25:
        rows=sum((json.loads((DELAY/f'B-{i}.json').read_text()) for i in range(0,64,8)),[])
        return [(r['prompt'],r['answer']) for r in rows]
    b=torch.load(SOURCE/'batch.pt',map_location='cpu')
    result=[]
    for tokens,att,valid in zip(b['input_ids'],b['attention_mask'],b['response_mask']):
        cut=len(tokens)-len(valid)
        result.append((tokens[:cut][att[:cut].bool()].tolist(),tokens[cut:][valid.bool()].tolist()))
    return result

@torch.inference_mode()
def prepare(step):
    folder=WORK/str(step)
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/'features.pt'
    if dest.exists():return
    rows=trajectories(step)
    held=json.loads((HERE.parent/'gen2_preflight/fresh-panel.json').read_text())
    assert len(rows)==64 and len(held)==32
    assert not ({tuple(p) for p,a in rows}&{tuple(r['prompt']) for r in held})
    rng=np.random.default_rng(20261215)
    chosen=sorted(rng.choice(64,16,replace=False).tolist())
    offsets=np.cumsum([0]+[len(rows[i][1]) for i in chosen])
    indices=np.sort(rng.choice(offsets[-1],4096,replace=False))
    jobs=[(rows[i],indices[(indices>=lo)&(indices<hi)]-lo) for i,lo,hi in zip(chosen,offsets,offsets[1:])]
    jobs += [((r['prompt'],r['answer']),np.arange(len(r['answer']))) for r in held]
    objects={}
    for who in ('student','teacher'):
        net=load_net(BASE if who=='student' else BASE.parent/'teacher','cpu')
        if who=='student' and step==25:
            snap=snapshots(25,'cpu')[0]
            for name,p in net.named_parameters():p.copy_(snap.get_parameter(name))
        chunks=[]
        for j,((p,a),index) in enumerate(jobs):
            ids=torch.tensor(p+a[:-1])[None]
            h=net.model(ids,use_cache=False).last_hidden_state[0]
            chunks.append(h[torch.as_tensor(index)+len(p)-1].contiguous())
            if j%8==7:print(step,who,j+1,'of',len(jobs),flush=True)
        objects[who]=torch.cat(chunks)
        del net
    objects.update(chosen=chosen,indices=indices.tolist(),qids=[r['qid'] for r in held],lengths=[len(r['answer']) for r in held])
    tmp=dest.with_suffix('.tmp')
    torch.save(objects,tmp)
    tmp.replace(dest)

if __name__=='__main__':
    torch.set_num_threads(8)
    for step in (1,25):prepare(step)
