"""Aggregate conditional-KL sums over states and resample whole target questions."""
import gzip,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D=Path(__file__).resolve().parent
ORDER=['Self','Zero','Math','Simple','Code','WildChat','Empty-original','Empty-native','Global','Changed-prefix']
KINDS=['P0','P1','P2','P3']

def js(name,data):
    (D/name).write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')

def measure(frame):
    b=frame.base.sum();t=frame.transfer.sum()
    return dict(states=len(frame),sum_base=float(b),sum_transfer=float(t),recovered=float(b-t),
                mean_base=float(b/len(frame)),mean_transfer=float(t/len(frame)),E=float(1-t/b) if b else None)

def run():
    df=pd.read_json(D/'states.jsonl.gz',lines=True,precise_float=True)
    inputs=json.loads((D/'inputs.json').read_text())
    ids=inputs['groups']['Self']
    rng=np.random.default_rng(20261206)
    ix=rng.integers(len(ids),size=(10000,len(ids)))
    # Equalize donor multiplicity before inference. Every question contributes all of its eligible states.
    state=df.groupby(['group','kind','question','prefix','depth'],as_index=False)[['base','transfer']].mean()
    ref=state[state.group=='Self'][['kind','question','prefix','base']].copy()
    cuts={}
    for kind,r in ref.groupby('kind'):
        cuts[kind]=np.quantile(r.base,[1/3,2/3]).tolist()
    state['stratum']=[int(np.searchsorted(cuts[k],b,side='right')) for k,b in zip(state.kind,state.base)]
    matrix={};question={};anchor={};strata={};depths={};curves={};anchor_dist={}
    def interval(v):return np.percentile(v[np.isfinite(v)],[2.5,97.5]).tolist()
    for (g,k),r in state.groupby(['group','kind']):
        key=f'{g}/{k}';m=measure(r)
        mat=r.groupby('question')[['base','transfer']].sum().reindex(ids,fill_value=0).to_numpy()
        boot=mat[ix].sum(1)
        v=1-boot[:,1]/boot[:,0]
        m.update(ci=interval(v),questions=r.question.nunique(),near_zero=int((r.base<1e-8).sum()))
        matrix[key]=m;curves[key]=v
        question[key]={q:measure(a) for q,a in r.groupby('question')}
        strata[key]={str(j):measure(a) for j,a in r.groupby('stratum')}
        if k=='P3':depths[g]={str(j):measure(a) for j,a in r.groupby('depth')}
    for (g,k),r in df.groupby(['group','kind']):
        key=f'{g}/{k}'
        anchor[key]={a:measure(v) for a,v in r.groupby('anchor')}
        anchor_dist[key]=np.percentile([v['E'] for v in anchor[key].values()],[0,25,50,75,100]).tolist()
    contrasts={}
    for k in KINDS:
        for g in ORDER:
            if f'{g}/{k}' not in matrix:continue
            for control in ['Global','Changed-prefix','Empty-native']:
                l,r=f'{g}/{k}',f'{control}/{k}'
                if g==control or r not in curves:continue
                contrasts[f'{g}-{control}/{k}']=dict(diff=matrix[l]['E']-matrix[r]['E'],ci=interval(curves[l]-curves[r]))
    js('results.json',dict(matrix=matrix,paired_contrasts=contrasts,P3_by_depth=depths,kl_tertiles=cuts,by_kl=strata,
                           anchor_percentiles=anchor_dist,bootstrap=dict(seed=20261206,draws=10000,unit='target question')))
    js('by_question.json',question);js('by_anchor.json',anchor)
    grid=np.array([[matrix.get(f'{g}/{k}',{}).get('E',np.nan) for k in KINDS] for g in ORDER])
    fig,ax=plt.subplots(figsize=(7,5.6))
    value=max(1,np.nanmax(abs(grid)))
    im=ax.imshow(grid,aspect='auto',cmap='RdBu',vmin=-value,vmax=value)
    for i,j in np.ndindex(grid.shape):
        if np.isfinite(grid[i,j]):ax.text(j,i,f'{grid[i,j]:.3f}',ha='center',va='center',color='white' if abs(grid[i,j])>0.62*value else 'black')
    ax.set_xticks(range(4),['Empty','Reasoning','Reflection','Real CoT'])
    ax.set_yticks(range(len(ORDER)),ORDER);fig.colorbar(im,ax=ax,label='Aggregate KL recovery')
    fig.tight_layout();fig.savefig(D/'recovery.png',dpi=155);plt.close(fig)
if __name__=='__main__':run()
