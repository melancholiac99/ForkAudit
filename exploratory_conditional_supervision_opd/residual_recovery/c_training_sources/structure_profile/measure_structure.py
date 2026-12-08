"""Question-held-out association audit of actual trajectory AdamW responses."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from transformers import AutoTokenizer

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import data

names = ['pair_in_other_top16_rate','both_sampled_count_min','conditional_entropy',
         'top1_probability','depth','reverse_C','aligned_A','teacher_minus_student_margin']
categories = ['two_numeric','one_numeric','symbol_or_latex','single_letter','other']
blocks = {'lexical':list(range(8,13)), 'recurrence':[0,1], 'state':[2,3,4], 'instruction':[5,6,7]}
def classify(words):
    numeric = [bool(re.fullmatch(r'[+-]?\d+(?:\.\d+)?',w)) for w in words]
    if all(numeric): return 0
    if any(numeric): return 1
    if any('\\' in w or not w or all(not c.isalnum() for c in w) for w in words): return 2
    if any(re.fullmatch('[a-zA-Z]',w) for w in words): return 3
    return 4

def features(target):
    tok=AutoTokenizer.from_pretrained(data.MODEL,local_files_only=True)
    values=np.zeros((len(target),13))
    for x in data.load():
        idx=np.where(target[:,0]==x['q'])[0]
        ids=x['ids'].numpy()
        lp=x['lp'].double().numpy()
        lq=x['lq'].double().numpy()
        drawn=x['tok'][x['pred']+1].tolist()
        freq=Counter(drawn)
        w=np.exp(lp-lp.max(1,keepdims=True)); w/=w.sum(1,keepdims=True)
        entropy=-(w*np.log(w)).sum(1)
        hits={}
        for k in idx:
            _,t,i,j,_,a,c=target[k]
            t,i,j=map(int,(t,i,j))
            u=np.flatnonzero(ids[t]==i).item();v=np.flatnonzero(ids[t]==j).item()
            key=tuple(sorted((i,j)))
            if key not in hits:
                count=((ids==i).any(1)&(ids==j).any(1)).sum()
                typ=classify([tok.decode([z]).strip() for z in key])
                hits[key]=(count,typ)
            count,typ=hits[key]
            values[k,:8]=[(count-1)/(len(ids)-1),min(freq[z]-(drawn[t]==z) for z in key),
                           entropy[t],np.exp(lp[t].max()),t/(len(ids)-1),-c,a,
                           (lq[t,u]-lq[t,v])-(lp[t,u]-lp[t,v])]
            values[k,8+typ]=1
    return values

def predict(x,y,q,fold):
    pred=np.empty(len(y))
    for f in range(5):
        test=fold[q]==f
        if not test.any(): continue
        train=~test
        z=(x-x[train].mean(0))/np.maximum(x[train].std(0),1e-8)
        z=np.column_stack((np.ones(len(x)),z)); xt=z[train]; yt=y[train]
        def obj(b):
            v=xt@b
            reg=b.copy();reg[0]=0
            return np.logaddexp(0,v).sum()-v@yt+reg@reg/2, xt.T@(expit(v)-yt)+reg
        fit=minimize(obj,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B')
        assert fit.success
        pred[test]=expit(z[test]@fit.x)
    return pred

def auc(y,p,weights):
    order=np.argsort(p)
    start=np.r_[0,np.where(np.diff(p[order]))[0]+1]
    pos=np.add.reduceat(weights[order]*y[order],start)
    neg=np.add.reduceat(weights[order]*(1-y[order]),start)
    return pos@(np.cumsum(neg)-neg/2)/(pos.sum()*neg.sum())

def describe(x,y,q,fold):
    rng=np.random.default_rng(42)
    prompts,inv=np.unique(q,return_inverse=True)
    draws=rng.multinomial(len(prompts),np.full(len(prompts),1/len(prompts)),size=500)
    out={'n':len(y),'positive':int(y.sum()),'prompts':len(prompts),
         'median_negative_positive':{n:[np.median(x[y==v,j]) for v in (0,1)] for j,n in enumerate(names)},
         'lexical_n_positive':{n:[int(x[:,8+j].sum()),int(y@x[:,8+j])] for j,n in enumerate(categories)}}
    out['auc']={}
    for name,cols in {**blocks,'student_only':blocks['lexical']+blocks['recurrence']+blocks['state'],
                      'all':list(range(13))}.items():
        p=predict(x[:,cols],y,q,fold)
        out['auc'][name]=[auc(y,p,np.ones(len(y))),*np.quantile([auc(y,p,w[inv]) for w in draws],[.025,.975])]
    return out

if __name__=='__main__':
    t=np.load(here.parent/'targets.npz')['targets']; res=np.load(here.parent/'responses.npz')
    grid=t[:,4].astype(bool); tr=res['trajectory'][:,1]; own=res['self_grid'][:,1]
    neg=np.flatnonzero(grid)[own<0]
    x=features(t); q=t[:,0].astype(int)
    fold=np.zeros(64,dtype=int);fold[np.random.default_rng(42).permutation(64)]=np.arange(64)%5
    assert len(t)==21590 and grid.sum()==665 and (tr[neg]>0).sum()==211
    out={k:describe(x[idx],(tr[idx]>0).astype(float),q[idx],fold)
         for k,idx in [('self_negative',neg),('all_grid',np.flatnonzero(grid)),('non_grid',np.flatnonzero(~grid))]}
    out['self_negative_paired_gain']=int((tr[neg]>0).sum())
    out['grid_self_positive_to_trajectory_negative']=int(((own>0)&(tr[grid]<0)).sum())
    out['input_hashes']={f:hashlib.sha256((here.parent/f).read_bytes()).hexdigest() for f in ['targets.npz','responses.npz']}
    (here/'results.json').write_text(json.dumps(out,indent=2)+'\n')
