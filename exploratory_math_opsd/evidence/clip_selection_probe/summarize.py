"""Aggregate per-question sums and selected-token measurements; draw shared-scale figures."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

HERE=Path(__file__).resolve().parent
STEPS=(0,25,50,75,100,200)
TYPES=('empty','near_only','far_only','mixed')
QUANT=(0,.1,.25,.5,.75,.9,.99,1)
def read(path):return json.loads(path.read_text())
def dump(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def quant(x):return dict(zip(map(str,QUANT),np.quantile(x,QUANT).tolist()))
def identities(t):
    return (t[:,-2]+2*t[:,-1]).astype(int)
def token_stats(t,all_w,total):
    w=t[:,8]
    return dict(count=len(t),fraction=len(t)/total,positions=len(set(zip(t[:,1],t[:,2]))),
                q_sum=t[:,4].sum(),p_sum=t[:,5].sum(),force=w.sum(),budget_share=w.sum()/all_w,
                force_mean=w.mean(),force_quantiles=quant(w),teacher_first_fraction=t[:,-2].mean(),
                student_first_fraction=t[:,-1].mean(),top1={key:dict(count=int((identities(t)==i).sum()),
                force=float(w[identities(t)==i].sum())) for i,key in enumerate(('neither','teacher_only','student_only','both'))})
def aggregates(rows):
    out={'positions':sum(r['positions'] for r in rows)}
    for k in rows[0]:
        if k in ('positions','type','step','question'):continue
        v=np.array([r[k] for r in rows])
        total,n=v[:,:2].sum(0)
        out[k]=dict(total=total,valid=int(n),mean=total/n if n else None)
        if v.shape[1]==3:out[k]['max']=v[:,2].max()
    return out

def heat(data,x,y,weights,name,xedges,yedges):
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True,layout='constrained')
    mats=[]
    for t in data:
        w=t[:,8] if weights else np.ones(len(t))
        mat,*_=np.histogram2d(t[:,x],t[:,y],bins=(xedges,yedges),weights=w/w.sum())
        assert abs(mat.sum()-1)<1e-9
        mats.append(mat.T)
    norm=LogNorm(vmin=min(z[z>0].min() for z in mats),vmax=max(z.max() for z in mats))
    for step,ax,z in zip(STEPS,axes.flat,mats):
        mesh=ax.pcolormesh(xedges,yedges,np.ma.masked_equal(z,0),norm=norm,cmap='viridis')
        ax.set(title='B' if not step else f'R@{step}',xscale='log',yscale='log',
               xlabel='Teacher probability',ylabel='Student probability' if y==5 else 'log(q/p)')
    fig.colorbar(mesh,ax=axes,label='Share of checkpoint force' if weights else 'Share of selected tokens')
    fig.savefig(HERE/(name+'.png'),dpi=150);plt.close(fig)

def main():
    columns=None
    parts=[]
    qs=[]
    for lane in range(4):
        d=np.load(HERE/f'tokens-{lane}.npz')
        parts.append(d['values'])
        names=d['fields'].tolist()
        assert columns is None or columns==names
        columns=names
        with gzip.open(HERE/f'questions-{lane}.jsonl.gz','rt') as f:qs.extend(json.loads(s) for s in f)
    all_t=np.concatenate(parts)
    by_step=[all_t[all_t[:,0]==k] for k in STEPS]
    results={}
    cdfs={}
    for step,t in zip(STEPS,by_step):
        rows=[r for r in qs if r['step']==step]
        assert len({r['question'] for r in rows})==100 and sum(r['positions'] for r in rows)==84647
        allpos=aggregates(rows)
        types={key:aggregates([r for r in rows if r['type']==i]) for i,key in enumerate(TYPES)}
        near=t[:,6]<np.log(2)
        w=t[:,8]; total=w.sum()
        assert abs(total-allpos['R_repulsive_half_L1']['total'])<1e-8
        groups={s:token_stats(t[m],total,len(t)) for s,m in [('near',near),('far',~near)]}
        for s,g in groups.items():g['position_fraction']=g['positions']/84647
        bins=np.searchsorted(np.log([1.5,2,5,20]),t[:,6],side='right')
        ratios,inv=np.unique(t[:,6],return_inverse=True)
        cumulative=np.cumsum(np.bincount(inv,weights=w))/total
        cdfs[f'log_ratio_{step}']=ratios
        cdfs[f'cdf_{step}']=cumulative
        weighted={}
        for i,name in [(4,'q'),(5,'p'),(6,'log_ratio')]:
            idx=np.argsort(t[:,i]); acc=w[idx].cumsum()/total
            weighted[name]=dict(zip(('p10','p50','p90'),t[idx[np.searchsorted(acc,[.1,.5,.9])],i].tolist()))
        results[step]=dict(groups=groups,types=types,all=allpos,weighted_quantiles=weighted,
            type_fractions={s:v['positions']/84647 for s,v in types.items()},
            ratio_bins=[dict(count=int((bins==i).sum()),force=w[bins==i].sum(),share=w[bins==i].sum()/total) for i in range(5)],
            r_eq=np.exp(ratios[np.searchsorted(cumulative,.5)]))
    np.savez_compressed(HERE/'weighted_cdf.npz',**cdfs)
    for s,arr in zip(STEPS,by_step):
        results[s]['same_token_as_B']=len(set(map(tuple,arr[:,[1,2,3]]))&set(map(tuple,by_step[0][:,[1,2,3]])))/len(arr)
    dump(HERE/'results.json',results)
    def edges(col):return np.geomspace(all_t[:,col].min()*.999,all_t[:,col].max()*1.001,49)
    for y,usew,name in [(5,False,'frequency'),(5,True,'force'),(6,True,'ratio_force')]:
        heat(by_step,4,y,usew,name,edges(4),edges(y))
    fig,ax=plt.subplots()
    for s in ('near','far'):
        ax.plot(STEPS,[results[k]['groups'][s]['budget_share'] for k in STEPS],marker='o',label=s)
    ax.set(xlabel='Update',ylabel='Share of original negative repulsion budget',ylim=(0,1));ax.legend()
    fig.savefig(HERE/'budget.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for s in ('full','R','N','F'):
        for ax,metric in zip(axes,('L1','cos_R')):
            ax.plot(STEPS,[results[k]['all'][s+'_'+metric]['mean'] for k in STEPS],marker='.',label=s)
            ax.set(xlabel='Update',ylabel='Mean gradient L1' if metric=='L1' else 'Mean cosine with R')
    axes[0].legend();fig.savefig(HERE/'gradients.png',dpi=150);plt.close(fig)

if __name__=='__main__': main()
