import argparse
import csv
import json
import sys
import time

import numpy as np
import torch

from data import CACHE, EXP, HERE, load, save
from engine import effect,first_step,getgrad,norm,rawscore,setup


def store(name,arr):
    f=CACHE/(name+'.npz')
    tmp=f.with_suffix('.partial.npz')
    np.savez_compressed(tmp,**arr)
    tmp.replace(f)


def heldout(model,g,updated,rank):
    shared=HERE.parent/'shared_direction'
    sys.path.insert(0,str(shared))
    from packets import HIGH,prepare
    packets,state=prepare()
    candidates=np.load(HIGH/'candidate_scores.npz')
    meta=candidates['meta'][state]
    names=json.loads((HIGH/'results.json').read_text())['questions']
    lookup={(names[q],src,d):i for i,(q,src,d,_) in enumerate(meta)}
    with (HIGH/'matches_5pct.csv').open() as f: events=list(csv.DictReader(f))
    loc=np.load(shared/'local_distortion.npz')
    sel=((loc['signed_A']>0)&(loc['signed_C']<0)).all(1)
    assert sel.sum()==108
    requested={}
    for i,event in enumerate(events):
        if not sel[i//2]:continue
        j=lookup[event['qid'],int(event['archive']),int(event['depth'])]
        lo,hi=int(event['lo']),int(event['hi'])
        if i%2:lo,hi=hi,lo
        requested.setdefault(j,[]).append((i,lo,hi))
    records=[]
    for n,(kind,ix,tokens,rows,ids,_) in enumerate(packets):
        if kind!='pairs' or n%4!=rank:continue
        targets=[]; keys=[]
        for r,j in enumerate(ix):
            for i,u,v in requested.get(j,[]):
                targets.append([0,r,u,v]); keys.append(i)
        if not targets:continue
        x=dict(tok=torch.tensor(tokens),pred=torch.tensor(rows))
        out=effect(model,x,np.array(targets),g,updated)
        records.extend([i,float(a),float(b)] for i,(a,b) in zip(keys,out))
    store(f'held_{rank}',dict(records=np.array(records).reshape(-1,3)))


def run(rank):
    start=time.monotonic(); model=setup();data=load()
    all_targets=np.load(HERE/'targets.npz')['targets']
    g={k:v.cuda() for k,v in torch.load(CACHE/'full.pt',mmap=True,weights_only=True).items()}
    params=dict(model.named_parameters())
    updated=first_step(params,g)
    for x in data[rank::4]:
        idx=np.where(all_targets[:,0]==x['q'])[0]
        if not len(idx):continue
        out=effect(model,x,all_targets[idx],g,updated)
        store('fullq'+str(x['q']),dict(idx=idx,out=out))
    heldout(model,g,updated,rank)
    del g,updated
    for x in data[rank::4]:
        q=x['q'];idx=np.where(all_targets[:,0]==q)[0]
        if not len(idx):continue
        name='question'+str(q)
        if (CACHE/(name+'.npz')).exists():continue
        v=getgrad(model,x)
        whole=effect(model,x,all_targets[idx],v)
        del v
        sel=idx[all_targets[idx,4].astype(bool)]
        self_rows=[];self_idx=[]
        for t in np.unique(all_targets[sel,1]).astype(int):
            hits=sel[all_targets[sel,1]==t]
            v=getgrad(model,x,t)
            self_rows.extend(effect(model,x,all_targets[hits],v))
            self_idx.extend(hits.tolist())
            del v
        store(name,dict(idx=idx,trajectory=whole,self_idx=np.asarray(self_idx,dtype=int),
                        own=np.asarray(self_rows).reshape(-1,2)))
        print('completed question',q,len(sel),round(time.monotonic()-start,1),flush=True)
    save(HERE/f'worker_{rank}.json',dict(seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('rank',type=int); run(p.parse_args().rank)
