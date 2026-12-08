"""Score native Phi paths in a prefix tree, with ordinary independent forward checks."""
import argparse
from collections import defaultdict
import math
import torch
from panel import HERE,VOL,OLD,read,save,digest,TEACHER
from common import model
from score_step import unit_scores
from run_step import available_device


def make_tree(prompt,observed,ends):
    limit=max(n for n,path in ends)
    seq=list(prompt+observed[:limit])
    parent=list(range(-1,len(seq)-1));depth=list(range(len(seq)))
    children={(i-1,v):i for i,v in enumerate(seq)}
    requests=[]
    for n,path in ends:
        at=len(prompt)+n-1
        slots=[]
        for j,v in enumerate(path):
            slots.append((at,v))
            if j+1<len(path):
                node=children.get((at,v))
                if node is None:
                    node=len(seq);children[at,v]=node;seq.append(v);parent.append(at);depth.append(depth[at]+1)
                at=node
        requests.append(slots)
    return seq,parent,depth,requests


@torch.inference_mode()
def branches(net,prompt,observed,ends,device):
    seq,parent,depth,slots=make_tree(prompt,observed,ends)
    # Each row attends only to itself and its own ancestors.
    ancestry=torch.zeros((len(seq),len(seq)),dtype=torch.bool)
    for j,p in enumerate(parent):
        if p>=0:ancestry[j,:j]=ancestry[p,:j]
        ancestry[j,j]=True
    mask=torch.zeros(ancestry.shape).masked_fill_(~ancestry,torch.finfo(torch.float32).min).to(device)[None,None]
    hs=net.model(input_ids=torch.tensor([seq],device=device),
                 position_ids=torch.tensor([depth],device=device),attention_mask=mask,use_cache=False).last_hidden_state[0]
    positions=sorted({p for row in slots for p,v in row});index={p:i for i,p in enumerate(positions)}
    lp=net.lm_head(hs[positions]).log_softmax(-1)
    return [sum(lp[index[p],v].item() for p,v in row) for row in slots]


def main(device):
    if device=='auto':device=available_device()
    d=read(VOL/'design.json');assert digest(VOL/'design.json')==read(HERE/'manifest.json')['design']
    net=model(TEACHER,device,torch.float32).requires_grad_(False)
    src=read(OLD/'teacher.json');assert src['design']==digest(OLD/'design.json')
    train=[src['train']]
    with torch.no_grad():
        for rows in d['train'][1:]:
            train.append([unit_scores(net,r,'T',device).tolist() for r in rows])
    groups=defaultdict(list)
    for n,z in enumerate(d['cases']):groups[z['i']].append((n,z))
    q=[None]*len(d['cases']);checks=[]
    with torch.inference_mode():
        for j,(i,items) in enumerate(groups.items()):
            r=d['traj'][i]
            paths=[(z['t'],z[side][2]) for n,z in items for side in ['a','b']]
            scores=branches(net,r['tp'],r['tr'],paths,device)
            if j<3:
                for ix in range(2):
                    t,path=paths[ix];h=r['tp']+r['tr'][:t]
                    ids=torch.tensor([h+path],device=device)
                    v=net.model(ids,use_cache=False).last_hidden_state[0,len(h)-1:-1]
                    true=-torch.nn.functional.cross_entropy(net.lm_head(v),ids[0,len(h):],reduction='sum').item()
                    checks.append(abs(scores[ix]-true))
                assert max(checks)<.002,checks
            for k,(n,z) in enumerate(items):q[n]=scores[2*k]-scores[2*k+1]
            if j%8==0:print('Phi trajectories scored',j+1,'/',len(groups),flush=True)
    assert all(math.isfinite(x) for x in q)
    save(VOL/'phi.json',dict(design=digest(VOL/'design.json'),train=train,margin=q,checks=checks,device=device))
    print('Phi done',len(q),max(checks),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='auto');main(p.parse_args().device)
