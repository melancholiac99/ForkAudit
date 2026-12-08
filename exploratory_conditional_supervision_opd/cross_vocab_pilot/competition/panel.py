"""Freeze native high-probability continuation pairs on archived held-out trajectories."""
import math
import random
import sys
import unicodedata
from collections import Counter,defaultdict
from itertools import combinations,zip_longest
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent/'compensation'))
from design import BASE,STORE,STUDENT,TEACHER,SpanCodec,atomic,digest,read,save,stable,tokenizer,tokens
from common import message

VOL=STORE/'natural-competition'
VOL.mkdir(exist_ok=True)
ROOT=HERE.parents[2]
ARCH=ROOT/'exploratory_teacher_shift_recovery'
CACHE=Path('/dev/shm/opd-high-probability-reversals')
OLD=STORE/'compensation-step'
FROZEN=STORE.parent/'sparse-preference-v1/frozen/base/batch.pt'
ARMS=('Strict','Mismatch','Combined')


def group(a,b):
    if all(not any(c.isalpha() for c in s) for s in (a,b)):
        return 'symbol/number'
    if any('\\' in s or any(unicodedata.category(c)=='Sm' for c in s) for s in (a,b)):
        return 'math/TeX'
    if all(s.strip().isalpha() for s in (a,b)):return 'word'
    return 'mixed'


def train_sets(st,tt,holdout):
    b=torch.load(FROZEN,map_location='cpu',weights_only=True)
    length=b['response_mask'].shape[1]
    msgs=pq.read_table(BASE/'train.parquet',columns=['prompt'])['prompt'].to_pylist()
    # Exact prompt IDs identify the four logged prompts and the saved Base trajectories.
    old=read(OLD/'design.json')['train']
    forbidden={tuple(r['sp']) for r in old}|{tuple(v['sp']) for v in holdout}
    lookup={tuple(x):i for i,x in enumerate(b['input_ids'][:,:-length].tolist())}
    lookup={tuple(x for x,m in zip(ids,b['attention_mask'][i,:-length].tolist()) if m):i for ids,i in lookup.items()}
    rep=[]
    for j,msg in enumerate(msgs):
        sp=tuple(tokens(st,msg))
        if sp in forbidden or sp not in lookup:continue
        i=lookup[sp];mask=b['response_mask'][i].bool()
        sr=b['input_ids'][i,-length:][mask].tolist()[:128]
        text,tr,units=atomic(st,SpanCodec(tt),sr)
        counts=Counter(z['kind'] for z in units)
        n=min(16,counts['Strict'],counts['Mismatch'])
        if not n:continue
        forbidden.add(sp)
        rep.append((j,msg,sp,sr,tr,n,units))
        if len(rep)==8:break
    assert len(rep)==8
    sets=[old]
    for jj in (0,4):
        rng=random.Random(42);rows=[]
        for j,msg,sp,sr,tr,n,units in rep[jj:jj+4]:
            picked=[z for arm in ARMS[:2] for z in rng.sample([s for s in units if s['kind']==arm],n)]
            rows.append(dict(index=j,sp=list(sp),tp=tokens(tt,msg),sr=sr,tr=tr,units=picked))
        sets.append(rows)
    return sets


def main():
    st,tt=tokenizer(STUDENT),tokenizer(TEACHER);codec=SpanCodec(tt)
    raw=read(ARCH/'independent_rollouts/Self.json')
    inputs=read(ARCH/'inputs.json')['prompts']
    sc=np.load(CACHE/'Base.npz');sup=np.load(CACHE/'support.npz')
    support=sup['ids'];meta=sup['meta'];logits=sc['fp32'];norm=sc['logZ']
    seen=defaultdict(lambda:defaultdict(list));ds=[];counts=Counter()
    dec=lambda ids:st.decode(ids,clean_up_tokenization_spaces=False)
    for i,rr in enumerate(raw):
        name=rr['name'];msg=message(inputs[name]['raw']);sp=tokens(st,msg);tp=tokens(tt,msg)
        assert sp==rr['prompt_ids'];ids=rr['ids'][:768];text=dec(ids)
        ref=codec.native(text)
        if ref is None:
            counts['unencodable_trajectory']+=1
            ds.append(dict(q=name,sp=sp,tp=tp,sr=ids,tr=[]));continue
        ds.append(dict(q=name,sp=sp,tp=tp,sr=ids,tr=list(ref)))
        idxs=np.flatnonzero((meta[:,0]==i)&(meta[:,1]==0)&(meta[:,2]<len(ids)))
        assert list(meta[idxs,3])==ids
        for ix in idxs:
            pos=int(meta[ix,2]);counts['states']+=1
            eligible=np.flatnonzero(logits[ix]-norm[ix]>=math.log(.05))
            if len(eligible)<2:continue
            h=dec(ids[:pos]);pre=codec.native(h)
            if pre is None or '\ufffd' in h or tuple(ref[:len(pre)])!=pre:continue
            opts=[]
            for col in eligible:
                tok=int(support[ix,col])
                if tok in st.all_special_ids:continue
                joined=dec(ids[:pos]+[tok]);v=joined[len(h):]
                if not joined.startswith(h) or not v.strip() or '\ufffd' in v:continue
                path=codec.native(joined)
                if not path or path[:len(pre)]!=pre or len(path)<=len(pre):continue
                tail=path[len(pre):]
                if codec.decode(tp+list(pre)+list(tail))!=codec.decode(tp+list(pre))+v:continue
                opts.append((tok,v,list(tail),float(logits[ix,col]-norm[ix]),int(col)+1))
            for a,b in combinations(sorted(opts),2):
                if abs(a[3]-b[3])>math.log(2) or max(len(a[2]),len(b[2]))==1:continue
                if a[1].startswith(b[1]) or b[1].startswith(a[1]):continue
                key=(a[0],b[0],a[1],b[1])
                seen[key][i].append(dict(i=i,j=pos,t=len(pre),a=a,b=b))
                counts['eligible_state_pairs']+=1
    bins=defaultdict(list)
    for k,g in seen.items():
        if len(g)>1:bins[group(k[2],k[3])].append(k)
    identities=[x for xs in zip_longest(*(sorted(v,key=stable) for k,v in sorted(bins.items()))) for x in xs if x]
    cases=[]
    for seqno,k in enumerate(identities):
        sites=seen[k]
        for i in sorted(sites,key=lambda i:stable(k,i))[:8]:
            z=min(sites[i],key=lambda r:stable(k,i,r['j']))
            cases.append(dict(**z,group=group(k[2],k[3]),initial64=seqno<64))
    assert cases
    train=train_sets(st,tt,ds)
    save(VOL/'design.json',dict(traj=ds,cases=cases,train=train))
    src=[ARCH/'inputs.json',ARCH/'independent_rollouts/Self.json',CACHE/'Base.npz',CACHE/'support.npz',FROZEN,OLD/'design.json',OLD/'teacher.json']
    save(HERE/'manifest.json',dict(counts=dict(counts),identities=len(identities),cases=len(cases),
        repeatable={k:len(v) for k,v in bins.items()},included_questions=len({z['i'] for z in cases}),
        train=[[dict(prompt=r['index'],per_arm=len(r['units'])//2) for r in batch] for batch in train],
        design=digest(VOL/'design.json'),source={str(p):digest(p) for p in src}))
    print('panel ready',len(cases),len(identities),counts,flush=True)


if __name__=='__main__':
    main()
