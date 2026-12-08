"""Base JVP overlap at the original A displacement. Condition on pair-average MSE slope."""
import json
import numpy as np
from common import HERE, SHARED, S0, load_panel, preference_changes

def values(p,q,t):
    dp=(2*t*p).mean(1)
    dq=(2*t*q).mean(1)
    pos=dp>0
    neg=~pos
    return dict(
        coverage=np.stack([dp,dp+dq],1),
        Q_positive_given_P_positive=np.stack([pos*(dq>0),pos],1),
        Q_positive_given_P_nonpositive=np.stack([neg*(dq>0),neg],1),
        rescued_given_P_nonpositive=np.stack([neg*(dp+dq>0),neg],1),
        spoiled_given_P_positive=np.stack([pos*(dp+dq<=0),pos],1),
        positive_Q_gain_on_P_positive=np.stack([np.maximum(dq,0)*pos,np.maximum(dq,0)],1),
        cosine=np.stack([(p*q).sum(1),(p*p).sum(1),(q*q).sum(1)],1),
        P_positive=np.stack([pos,np.ones(len(p))],1))

def main():
    g=np.array(json.loads((SHARED/'geometry.json').read_text())['gram'])
    tables=[]
    for fold in (0,1):
        a=np.load(SHARED/f'A{fold}.npz');f=np.load(SHARED/f'F{fold}.npz')
        np.testing.assert_array_equal(a['state'],f['state'])
        old,teacher,idx,near,dyad=load_panel(a['state'])
        unit=S0/np.sqrt(g[fold,fold])
        scale=g[fold,fold+2]/g[fold+2,fold+2]
        target,p=preference_changes(old,teacher,unit*scale*f['pairs'].astype(float),idx)
        _,total=preference_changes(old,teacher,unit*a['pairs'].astype(float),idx)
        tables.append(values(p[near],(total-p)[near],target[near]))
    d,index=np.unique(np.sort(dyad[near],axis=1),axis=0,return_inverse=True)
    index=index.ravel()
    freq=np.random.default_rng(42).multinomial(32,[1/32]*32,size=10000)
    weights=np.vstack([np.ones(len(d)),freq[:,d[:,0]]*freq[:,d[:,1]]])
    def estimate(k,v):
        sums=weights@np.stack([np.bincount(index,weights=x,minlength=len(d)) for x in v.T],1)
        return sums[:,0]/(np.sqrt(sums[:,1]*sums[:,2]) if k=='cosine' else sums[:,1])
    result={}
    for k in tables[0]:
        vals=[estimate(k,x[k]) for x in tables]
        z=estimate(k,tables[0][k].astype(float)+tables[1][k])
        result[k]=dict(pooled=z[0],prompt_95=np.quantile(z[1:],[.025,.975]).tolist(),folds=[x[0] for x in vals])
    (HERE/'function_overlap.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
