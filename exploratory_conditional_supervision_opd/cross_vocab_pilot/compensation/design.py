"""Build score-blind atomic units from archived token IDs."""
import hashlib
import json
import random
import sys
from pathlib import Path
from collections import Counter

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
from alignment import SpanCodec
from common import BASE, MATH, STORE, STUDENT, TEACHER, digest, question, save, tokenizer, tokens

WORK = STORE/'compensation-step'
WORK.mkdir(exist_ok=True)
SEED = 42


def read(path):
    return json.loads(path.read_text())


def stable(*parts):
    return hashlib.sha256(repr((SEED, *parts)).encode()).hexdigest()


def boundaries(ids, decode, text):
    offsets = {}
    for i in range(len(ids)+1):
        s = decode(ids[:i])
        if '\ufffd' not in s and text.startswith(s):
            offsets.setdefault(len(s), []).append(i)
    return {n:idx[0] for n,idx in offsets.items() if len(idx)==1}


def atomic(st, codec, ids):
    dec = lambda u:st.decode(u, clean_up_tokenization_spaces=False)
    text = dec(ids)
    ti = codec.native(text)
    if ti is None:
        return text, [], []
    td = lambda u:codec.decode(codec.anchor+list(u))[1:]
    sb, tb = boundaries(ids,dec,text), boundaries(ti,td,text)
    edges = sorted(sb.keys() & tb.keys())
    units = []
    for a,b in zip(edges, edges[1:]):
        s,e,t,u = sb[a], sb[b], tb[a], tb[b]
        if (e<=s or u<=t or max(e-s,u-t)>8 or
                sum(a<x<b for x in sb)!=e-s-1 or sum(a<x<b for x in tb)!=u-t-1 or
                set(ids[s:e]) & set(st.all_special_ids) or
                codec.native(text[:a])!=ti[:t] or codec.native(text[:b])!=ti[:u]):
            continue
        units.append(dict(a=a,b=b,s=s,e=e,t=t,u=u,kind='Strict' if e-s==u-t==1 else 'Mismatch'))
    return text, list(ti), units


def shape(s):
    return (s[:len(s)-len(s.lstrip())], tuple(dict.fromkeys(
        'L' if c.isalpha() else 'D' if c.isdigit() else 'S' if c.isspace() else 'P' for c in s.strip())))


def canonical_question(s):
    return ' '.join(s.casefold().split())


def main():
    st,tt = tokenizer(STUDENT),tokenizer(TEACHER)
    codec=SpanCodec(tt)
    dapo=pq.read_table(BASE/'train.parquet',columns=['prompt'])['prompt'].to_pylist()[:4]
    raw=read(STORE/'Direct-1/steps.json')[0]
    assert raw['step']==1 and raw['prompts']==[tokens(st,msg) for msg in dapo]
    rng=random.Random(SEED)
    train=[]
    for i,(msg,ids) in enumerate(zip(dapo,raw['replies'])):
        text,ti,units=atomic(st,codec,ids)
        groups={key:[z for z in units if z['kind']==key] for key in ('Strict','Mismatch')}
        n=min(16,*map(len,groups.values()))
        if not n:
            continue
        picked=[z for group in groups.values() for z in rng.sample(group,n)]
        train.append(dict(index=i,sp=tokens(st,msg),tp=tokens(tt,msg),sr=ids,tr=ti,units=picked))
    gold={r['unique_id']:r for r in map(json.loads,MATH.read_text().splitlines())}
    test=[];bank={}
    for r in read(STORE/'Base/generation.json'):
        qid=r['id']; problem=gold[qid]['problem']
        if any(canonical_question(problem) in canonical_question(msg[-1]['content']) for msg in dapo):
            continue
        msg=question(problem);ids=r['ids'][:128]
        text,ti,units=atomic(st,codec,ids)
        units=[z for z in units if z['kind']=='Mismatch']
        for z in units:
            key=(z['e']-z['s'],z['u']-z['t'],shape(text[z['a']:z['b']]))
            bank.setdefault(key,{}).setdefault(text[z['a']:z['b']],set()).add(qid)
        test.append((qid,msg,ids,text,ti,units))
    pairs=[]
    for qid,msg,ids,text,ti,units in test:
        sp,tp=tokens(st,msg),tokens(tt,msg)
        seen=set()
        for z in sorted(units,key=lambda z:stable(qid,z['a'])):
            a,b,s,e,t,u=[z[k] for k in ('a','b','s','e','t','u')]
            h,x=text[:a],text[a:b]
            if x in seen:continue
            opts=bank[e-s,u-t,shape(x)]
            for y in sorted((v for v,q in opts.items() if v!=x and q-{qid}),
                    key=lambda v:(abs(len(x.encode())-len(v.encode())),stable(qid,a,v))):
                sid=st.encode(h+y,add_special_tokens=False)
                if sid[:s]!=ids[:s] or len(sid)!=e:continue
                alt,tid,au=atomic(st,codec,sid)
                if not au or alt!=h+y or tid[:t]!=ti[:t] or len(tid)!=u:continue
                last=au[-1]
                if (last['a'],last['b'],last['kind'])!=(a,len(alt),'Mismatch'):continue
                pairs.append(dict(qid=qid,a=a,x=x,y=y,sm=[s,e],tm=[t,u],
                    S=[sp+ids[:e],sp+sid],T=[tp+ti[:u],tp+tid],
                    m=e-s,k=u-t))
                seen.add(x)
                break
            if len(seen)==2:break
    assert len(train)>0 and len(set(z['qid'] for z in pairs))>=2
    src=[STORE/'Direct-1/steps.json',STORE/'Base/generation.json',MATH,BASE/'train.parquet',
         STUDENT/'model.safetensors',*sorted(TEACHER.glob('*.safetensors'))]
    save(WORK/'design.json',dict(train=train,pairs=pairs))
    meta=dict(sha256={str(p):digest(p) for p in src}, design=digest(WORK/'design.json'),
        train_counts=[dict(Counter(z['kind'] for z in r['units'])) for r in train],
        heldout_eligible=len(test),heldout_questions=len(set(z['qid'] for z in pairs)),pairs=len(pairs))
    save(HERE/'design_manifest.json',meta)
    print(meta['train_counts'],meta['heldout_questions'],meta['pairs'],flush=True)


if __name__=='__main__':
    main()
