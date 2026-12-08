"""Teacher-blind conditional query policies and paired repair algebra."""
import hashlib
import itertools
import numpy as np

SEED=20261208
ARMS=("Random","Probability","Cheap","Contextual","Oracle")
FEATURES={"Probability":8,"Cheap":12,"Contextual":17}

def split(data):
    order=sorted(range(len(data)),key=lambda i:hashlib.sha256(
        ("pair-allocation-v1:"+data[i]["prompt"]).encode()).hexdigest())
    return order[:8],[order[8::2],order[9::2]]

def sigmoid(x):
    return 1/(1+np.exp(-x))

def grid_and_pool(lp,q):
    grid=np.unique(np.rint(np.linspace(0,len(lp)-1,64)).astype(int))
    positions=[k for k,t in enumerate(grid) if (np.exp(lp[t])>=.05).sum()>=3]
    assert len(positions)>=2
    decision=np.sort(np.random.default_rng(SEED+q).choice(positions,2,replace=False))
    keys=[(k,i,j) for k,t in enumerate(grid) for i,j in itertools.combinations(
          np.flatnonzero(np.exp(lp[t])>=.05),2)]
    return grid,decision,np.asarray(keys,dtype=int)

def features(lp,c,base,donor,keys):
    s,i,j=keys.T
    p=np.exp(lp)
    w=p/p.sum(1,keepdims=True)
    l=base[s,i]-base[s,j]
    h=w[s,i]*w[s,j]/(w[s,i]+w[s,j])
    d=c[s,i]/w[s,i]-c[s,j]/w[s,j]
    dl=donor[s,i]-donor[s,j]-l
    return np.column_stack((i,j,p[s,i],p[s,j],l,abs(l),sigmoid(l)*(1-sigmoid(l)),h,
         d,abs(d),sigmoid(lp[s,i]-lp[s,j]+d),h*abs(d),
         dl,abs(dl),dl*d,abs(d-dl),h*abs(d-dl)))

def repair(lp,c,lq,t,i,j):
    p=np.exp(lp[t])
    w=p/p.sum()
    exact=(lq[t,i]-lq[t,j])-(lp[t,i]-lp[t,j])
    return w[i]*w[j]/(w[i]+w[j])*(exact-(c[t,i]/w[i]-c[t,j]/w[j]))

def center(x):
    return x-x.mean(axis=0)

def fit(groups,n):
    xs=[];ys=[];ws=[]
    for x,y in groups:
        xs.append(center(x[:,:n]))
        ys.append(center(y))
        ws.append(np.full(len(y),1/len(y)))
    x,y,w=np.concatenate(xs),np.concatenate(ys),np.concatenate(ws)
    w/=w.sum()
    scale=np.sqrt(w@(x*x))
    scale[scale<1e-12]=1
    x=x/scale
    beta=np.linalg.solve(x.T@(w[:,None]*x)+.1*np.eye(n),x.T@(w*y))
    return beta/scale

def gaps(z,target,keys):
    k,i,j=keys.T
    return 100*abs(sigmoid(z[k,i]-z[k,j])-sigmoid(target[k,i]-target[k,j]))

def panel(values,keys,positions):
    return np.mean([values[keys[:,0]==k].mean() for k in positions])
