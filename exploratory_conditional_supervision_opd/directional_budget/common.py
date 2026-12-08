import csv
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
SHARED=EXP/'residual_recovery/shared_direction'
PANEL=SHARED.parent/'high_probability_reversals'
S0=.03580513411432603
LAMBDAS=(0.,1.,1.25,1.5,2.)
def trial(fold,l,s):
    return f'h{fold}_l{l:g}_s{s:g}'

def load_panel(state):
    archive=np.load(PANEL/'candidate_scores.npz')
    old,teacher,ids,meta=[archive[k][state] for k in ('Base','Teacher','ids','meta')]
    qs=json.loads((PANEL/'results.json').read_text())['questions']
    lookup={tuple(v[:3]):i for i,v in enumerate(meta)}
    rows=list(csv.DictReader((PANEL/'matches_5pct.csv').open()))
    q=np.array([qs.index(r['qid']) for r in rows])
    t=np.array([lookup[n,int(r['archive']),int(r['depth'])] for n,r in zip(q,rows)])
    def col(key):
        hit=ids[t]==np.array([int(r[key]) for r in rows])[:,None]
        assert (hit.sum(1)==1).all()
        return hit.argmax(1)
    i,j=col('lo'),col('hi')
    near=(np.abs(old[t,i]-old[t,j]).reshape(-1,2)<=np.log(1.10)).all(1)
    assert len(near)==3748 and near.sum()==1210
    return old.astype(float),teacher.astype(float),(t,i,j),near,q.reshape(-1,2)

def preference_changes(old,teacher,dz,idx):
    old,teacher,dz=[a.astype(float) for a in (old,teacher,dz)]
    w=np.exp(old-old.max(1,keepdims=True));w/=w.sum(1,keepdims=True)
    z=old-(old*w).sum(1,keepdims=True)
    var=(w*z*z).sum(1,keepdims=True)
    def residual(d):
        centered=d-(w*d).sum(1,keepdims=True)
        return centered-z*((w*z*centered).sum(1,keepdims=True)/np.where(var>0,var,1))
    t,i,j=idx
    def gap(x):return (x[t,i]-x[t,j]).reshape(-1,2)
    target=gap(residual(teacher-old));shift=gap(residual(dz))
    return target,shift

def scores(old,teacher,dz,idx):
    target,shift=preference_changes(old,teacher,dz,idx)
    t,i,j=idx
    def gap(x):return (x[t,i]-x[t,j]).reshape(-1,2)
    true=gap(teacher);start=gap(old);move=gap(dz)
    sign=np.sign(true)
    wrong=(sign*start<0).all(1);right=(sign*(start+move)>0).all(1)
    return dict(adjusted=(2*target*shift-shift**2).mean(1),linear=(2*target*shift).mean(1),
                contrast=(np.diff(target,axis=1)**2-np.diff(target-shift,axis=1)**2).ravel(),
                margin=(sign*move).mean(1),strict=(sign*move>0).all(1),final=right,
                flip_eligible=wrong,flip=wrong&right)

def base_gram():
    src=json.loads((EXP/'functional_only/cross_prompt_gradient/results.json').read_text())
    labels=['A0','A1','F0','F1','R0','R1']
    g=np.full((6,6),np.nan)
    for r in src['gram_rows']:
        if r['label'] not in labels:continue
        k=labels.index(r['label']);g[k,k]=r['norm2']
        for a,x in r['dot'].items():
            if a in labels:g[k,labels.index(a)]=g[labels.index(a),k]=x
    assert np.isfinite(g).all()
    return g

def coeff(g,fold,l):
    ai,fi=fold,fold+2
    k=g[ai,fi]/g[fi,fi]
    v=np.zeros(6);v[ai]=l;v[fi]=(1-l)*k
    return v/np.sqrt(v@g@v)

def geometry(g):
    eye=np.eye(6);q=[]
    out=[]
    for f in (0,1):
        a,axis=eye[f],eye[2+f];p=axis*(a@g@axis)/(axis@g@axis)
        r=a-p;q.append(r)
        norm=lambda x:float(np.sqrt(x@g@x))
        cos=lambda x,y:float(x@g@y/(norm(x)*norm(y)))
        out.append(dict(P_norm=norm(p),Q_norm=norm(r),A_F_cos=cos(a,axis),Q_to_held={k:cos(r,eye[i+1-f]) for i,k in [(0,'A'),(2,'F'),(4,'R')]},
          slope={str(l):dict(zip(('A','F','R'),(coeff(g,f,l)@g[:,[1-f,3-f,5-f]]).tolist())) for l in LAMBDAS}))
    return dict(folds=out,cross_Q_cos=cos(*q),gram=g.tolist())
