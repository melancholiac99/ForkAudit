"""Construct exactly the paired next-token states plus the original residual probe."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
HIGH=HERE.parent/'high_probability_reversals'
STORE=Path('/dev/shm/opd-cross-function')
sys.path.insert(0,str(HIGH))
from forward import trajectories, MODELS
from score import VOL, PROBE_SHA


def readcsv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def hash_prompt(p):
    return hashlib.sha256(b'20261207:'+np.asarray(p,dtype='<i8').tobytes()).hexdigest()


def prepare():
    prior=json.loads((HERE.parents[1]/'functional_only/cross_prompt_gradient/results.json').read_text())
    train_hashes={r['hash'] for r in prior['split']}
    archive=np.load(HIGH/'candidate_scores.npz')
    qs=json.loads((HIGH/'results.json').read_text())['questions']
    matches=readcsv(HIGH/'matches_5pct.csv')
    selected={(qs.index(r['qid']),int(r['archive']),int(r['depth'])) for r in matches}
    state=np.flatnonzero([tuple(r[:3]) in selected for r in archive['meta']])
    meta=archive['meta'][state]
    assert len(state)==len(selected)==3717
    packets=[]
    for name,q,src,p,a,cut in trajectories():
        assert hash_prompt(p) not in train_hashes
        ix=np.flatnonzero((meta[:,0]==q)&(meta[:,1]==src))
        if not len(ix):
            continue
        d=meta[ix,2]
        assert min(d)>=cut and np.array_equal(np.asarray(a)[d],meta[ix,3])
        packets.append(('pairs',ix,p+a[:max(d)],len(p)-1+d,archive['ids'][state[ix]],archive['Base'][state[ix]]))
    ref=np.load(HERE.parent/'Base.npz')
    path=VOL/'conditional-feedback/diagnostic.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==PROBE_SHA
    probe=torch.load(path,map_location='cpu')
    for i,row in enumerate(probe):
        p,a=list(row['prompt']),row['answer'].tolist()
        assert str(row['qid'])==str(ref['qid'][i]) and hash_prompt(p) not in train_hashes
        ix=np.arange(i*64,(i+1)*64)
        packets.append(('residual',ix,p+a[:-1],len(p)-1+np.arange(64),ref['ids'][i],ref['fp32'][i]))
    return packets,state


def shards(label):
    files=[STORE/f'{label}-rank{r}.pt' for r in range(4)]
    blocks={}
    for file in files:
        for key,(shape,start,v) in torch.load(file,mmap=True,map_location='cpu').items():
            blocks.setdefault(key,[]).append((shape,start,v))
    return blocks


def load_direction(label,weights):
    parts=shards(label)
    assert set(parts)==set(weights),(set(parts)-set(weights),set(weights)-set(parts))
    direction={}
    for key,p in weights.items():
        v=torch.empty_like(p)
        offset=0
        for shape,start,chunk in sorted(parts[key],key=lambda x:x[1]):
            assert shape==tuple(p.shape) and start==offset,(key,start,offset)
            v.view(-1)[start:start+chunk.numel()].copy_(chunk)
            offset+=chunk.numel()
        assert offset==p.numel()
        direction[key]=v
    return direction
