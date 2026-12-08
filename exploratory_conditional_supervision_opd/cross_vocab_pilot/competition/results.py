"""Paired readouts on frozen residual reversals, with endpoint-question resampling."""
import argparse
import gzip
import json
import math
import platform
from collections import Counter,defaultdict
from itertools import combinations
import numpy as np
import torch
from panel import ARMS,HERE,OLD,VOL,read,save,stable,digest,STUDENT,TEACHER,tokenizer


def select(cases,q):
    base=np.array([z['a'][3]-z['b'][3] for z in cases]);res=q-base
    by_id=defaultdict(list)
    for i,z in enumerate(cases):
        if abs(res[i])>=math.log(1.5):
            by_id[z['a'][0],z['b'][0]].append(i)
    pairs=[]
    for key,sites in by_id.items():
        rev=[(a,b) for a,b in combinations(sites,2) if res[a]*res[b]<0 and cases[a]['i']!=cases[b]['i']]
        if rev:
            a,b=min(rev,key=lambda ab:(abs(base[ab[0]]-base[ab[1]]),stable(key,ab)))
            pairs.append((a,b) if res[a]>0 else (b,a))
    return np.array(pairs,dtype=int).reshape(-1,2),base,res


def boot_weights(qids):
    if not len(qids):return np.empty((0,0))
    uq,inv=np.unique(qids,return_inverse=True);ends=inv.reshape(qids.shape)
    rng=np.random.default_rng(42)
    count=rng.multinomial(len(uq),np.full(len(uq),1/len(uq)),size=10000)
    w=count[:,ends[:,0]]*count[:,ends[:,1]]
    total=w.sum(1);w=w[total>0]
    return w/total[total>0,None]


def estimate(values,w):
    if not len(values):return None
    return dict(mean=float(np.mean(values)),ci=np.quantile(w@np.asarray(values,dtype=float),[.025,.975]).tolist())


def metrics(gains,w):
    return dict(both=estimate(np.all(gains>0,axis=1),w),away=estimate(np.all(gains<0,axis=1),w),
                gain=estimate(gains.mean(axis=1),w),both_n=int(np.all(gains>0,axis=1).sum()),
                away_n=int(np.all(gains<0,axis=1).sum()),n=len(gains))


def calibrated(q,base,v,pairs,questions):
    ans=[]
    for ends in pairs:
        mask=~np.isin(questions,questions[ends])
        alpha=np.dot(base[mask],(v-base)[mask])/np.dot(base[mask],base[mask])
        ans.append(abs(q[ends]-base[ends])-abs(q[ends]-(v[ends]-alpha*base[ends])))
    return np.array(ans)


def pack(path,records):
    raw=''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n' for r in records)
    path.write_bytes(gzip.compress(raw.encode(),mtime=0))


def run(final):
    d=read(VOL/'design.json');t=read(VOL/'phi.json');cases=d['cases'];q=np.array(t['margin'])
    assert t['design']==digest(VOL/'design.json')
    pairs,b0,res=select(cases,q);questions=np.array([z['i'] for z in cases])
    eq=questions[pairs];w=boot_weights(eq);tok=tokenizer(STUDENT)
    subset={
        'original64':np.array([cases[i]['initial64'] for i,j in pairs]),
        'within_1.25':np.max(abs(b0[pairs]),axis=1)<=math.log(1.25),
        'base_same_order':np.prod(b0[pairs],axis=1)>0,
        'both_options_mismatch':np.array([all(len(cases[i][s][2])>1 for i in e for s in ('a','b')) for e in pairs]),
        'teacher_ranking_reverses':np.prod(q[pairs],axis=1)<0}
    ideograph=lambda s:any('\u3400'<=c<='\u9fff' for c in s)
    han=np.array([ideograph(cases[i]['a'][1]+cases[i]['b'][1]) for i,j in pairs])
    subset.update(any_han=han,no_han=~han)
    subsets={k:(m,boot_weights(eq[m])) for k,m in subset.items()}
    remaining=np.flatnonzero(abs(res)>=math.log(1.5))
    summary=dict(sites=len(cases),identities=len({(z['a'][0],z['b'][0]) for z in cases}),
        selected=len(pairs),single_eligible=len(remaining),questions=len(set(eq.flat)),
        question_dyads=len(set(tuple(sorted(z)) for z in eq.tolist())),
        subsets={k:int(v.sum()) for k,v in subset.items()},
        groups=dict(Counter(cases[i]['group'] for i,j in pairs)),phi_checks=t['checks'],
        floor_prob=min(math.exp(z[k][3]) for z in cases for k in ('a','b')),
        max_odds=math.exp(float(max(abs(b0)))),batches=[],devices={'phi':t['device']})
    rows=[]
    for idx,z in enumerate(cases):
        traj=d['traj'][z['i']];a,b=z['a'],z['b']
        rows.append(dict(id=idx,q=traj['q'],pos=z['j'],teacher_pos=z['t'],a=a[0],b=b[0],text_a=a[1],text_b=b[1],
            phi_a=a[2],phi_b=b[2],lp_a=a[3],lp_b=b[3],rank_a=a[4],rank_b=b[4],group=z['group'],
            initial64=z['initial64'],base_cached=float(b0[idx]),teacher=float(q[idx])))
    refs=[]
    for i,j in pairs:
        entry=dict(positive=int(i),negative=int(j),a=cases[i]['a'][1],b=cases[i]['b'][1],group=cases[i]['group'])
        for key,h in [('h_positive',i),('h_negative',j)]:
            z=cases[h];traj=d['traj'][z['i']]
            entry[key]=tok.decode(traj['sr'][max(0,z['j']-26):z['j']],clean_up_tokenization_spaces=False)
        refs.append(entry)
    strict_fail=None;batch_gains=[]
    for ix in range(3):
        file=VOL/f'batch{ix}.json'
        if not file.exists():
            if final:raise ValueError(f'missing batch {ix}')
            break
        result=read(file);assert result['phi']==digest(VOL/'phi.json') and result['design']==t['design']
        base=np.array(result['base']);err=abs(q-base);out={};gs={}
        assert np.max(abs(b0-base))<.005
        for h,z in enumerate(rows):z['base']=float(base[h])
        for arm in ARMS:
            z=result['arms'][arm];v=np.array(z['margins']);g=err-abs(q-v);gs[arm]=g[pairs]
            out[arm]=dict(main=metrics(gs[arm],w),same_direction_n=int((np.prod((v-base)[pairs],axis=1)>0).sum()),temp=metrics(calibrated(q,base,v,pairs,questions),w),
                subsets={k:metrics(gs[arm][m],weights) for k,(m,weights) in subsets.items() if m.any()},
                all_residual_sites=dict(n=len(remaining),gain=float(g[remaining].mean()),toward=float((g[remaining]>0).mean())),
                norms={k:v for k,v in z.items() if k!='margins'})
            for n,r in enumerate(rows):r[f'B{ix}_{arm}']=float(v[n])
        if strict_fail is None:strict_fail=~np.all(gs['Strict']>0,axis=1)
        extra=(gs['Combined']-gs['Strict']).mean(axis=1)
        addition=dict(n=int(strict_fail.sum()),gain=estimate(extra[strict_fail],boot_weights(eq[strict_fail])))
        contrasts={a+' minus '+b:dict(
            gain=estimate((gs[a]-gs[b]).mean(1),w),
            both=estimate(np.all(gs[a]>0,axis=1).astype(float)-np.all(gs[b]>0,axis=1),w))
            for a,b in [('Strict','Mismatch'),('Combined','Strict')]}
        summary['batches'].append(dict(index=ix,arms=out,paired=contrasts,original_strict_fail=addition,
                checks=result['checks'],device=result['device']))
        batch_gains.append(gs)
    if batch_gains:
        summary['recurrent']={arm:dict(all_batches_both=int(np.logical_and.reduce(
            [np.all(z[arm]>0,axis=1) for z in batch_gains]).sum()),
            all_batches_mean_positive=int(np.logical_and.reduce([z[arm].mean(1)>0 for z in batch_gains]).sum())) for arm in ARMS}
    if final:
        save(HERE/'results.json',summary);pack(HERE/'sites.jsonl.gz',rows);pack(HERE/'reversals.jsonl.gz',refs)
    else:
        print(json.dumps({k:summary[k] for k in ('sites','identities','selected','single_eligible','questions','subsets','groups')},ensure_ascii=False))
        for batch in summary['batches']:
            print(batch['index'],{a:(batch['arms'][a]['main']['both_n'],batch['arms'][a]['main']['gain']) for a in ARMS})
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');run(p.parse_args().final)
