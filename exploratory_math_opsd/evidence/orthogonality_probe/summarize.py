"""Aggregate question-aligned position scalars and generate the three registered figures."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
QT=(10,25,50,75,90)


def describe(x):
    x=x[np.isfinite(x)]
    if not len(x):return dict(n=0)
    return dict(n=len(x),mean=x.mean(),mean_abs=np.abs(x).mean(),
                **{f'p{p}':v for p,v in zip(QT,np.percentile(x,QT))})


def main():
    arrays=[]; keys=[]
    for i in range(4):
        with np.load(HERE/f'positions-{i}.npz') as a:
            arrays.append(a['values'])
            keys.extend(zip(a['question'].tolist(),a['offset'].tolist()))
            fields=a['fields'].tolist(); steps=a['steps'].tolist(); masks=a['masks'].tolist()
    x=np.concatenate(arrays)
    assert len(set(keys))==len(x) and len(set(k for k,t in keys))==100
    assert sorted(set(k for k,t in keys))==json.loads((HERE/'inputs.json').read_text())['questions']
    assert np.array_equal(x[:,0,0],x[:,0,1],equal_nan=True)
    data=dict(positions=len(x),questions=100,sets={})
    for mi,mask in enumerate(masks):
        rows=data['sets'][mask]={}
        for j,step in enumerate(steps):
            v=dict(zip(fields,x[:,j,mi].T))
            b=dict(zip(fields,x[:,0,mi].T))
            ok=np.isfinite(v['cos']); together=ok&np.isfinite(b['cos'])
            c=v['cos'][ok]
            counts=dict(nonzero=int(ok.sum()),zero_U=int((v['norm_U']==0).sum()),
                        zero_G=int((v['norm_G']==0).sum()),either_zero=int((~ok).sum()),
                        empty=int((v['size_A']==0).sum()))
            d=rows[step]=dict(counts=counts,cos=describe(c),direction=describe(v['dir']),geometry=describe(v['geo']),
                weighted=v['dot'][ok].sum()/v['den'][ok].sum(),positive=(c>0).mean(),negative=(c<0).mean(),
                exact_zero=(c==0).mean(),near=(np.abs(c)<=.1).mean(),
                identity_max={f:np.nanmax(v[f]) for f in ('product_error','dot_error')})
            for subset,select in [('all',np.ones(len(ok),bool)),('defined',ok)]:
                d[subset]={f:describe(v[f][select]) for f in ('Cq','Cp','E','S','norm_U','norm_G','uniform')}
                d[subset]['Cq_minus_Cp']=describe((v['Cq']-v['Cp'])[select])
            ix=together
            direction=((v['geo']+b['geo'])/2*(v['dir']-b['dir']))[ix]
            geometry=((v['dir']+b['dir'])/2*(v['geo']-b['geo']))[ix]
            change=(v['cos']-b['cos'])[ix]
            residual=np.abs(change-direction-geometry).max()
            assert residual<1e-11
            d['common']=dict(n=int(ix.sum()),cos_change=change.mean(),direction_term=direction.mean(),
                geometry_term=geometry.mean(),max_residual=residual,
                mean_abs_S_before=np.abs(b['S'][ix]).mean(),mean_abs_S_after=np.abs(v['S'][ix]).mean(),
                fraction_abs_S_decreased=(np.abs(v['S'][ix])<np.abs(b['S'][ix])).mean(),
                mean_U_norm=v['norm_U'][ix].mean(),mean_G_norm=v['norm_G'][ix].mean(),
                mean_Cp=v['Cp'][ix].mean(),mean_E=v['E'][ix].mean(),
                mean_Cp_over_uniform=(v['Cp'][ix]/v['uniform'][ix]).mean())
    (HERE/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    figs=[
      ('cosines',[('Mean cosine',lambda v:v['cos']['mean']),('Mean |cosine|',lambda v:v['cos']['mean_abs']),('Fraction |cosine| ≤ 0.1',lambda v:v['near'])]),
      ('factors',[('Mean direction',lambda v:v['direction']['mean']),('Mean |direction|',lambda v:v['direction']['mean_abs']),('Mean geometry',lambda v:v['geometry']['mean'])]),
      ('concentration',[('Mean Cq − Cp',lambda v:v['defined']['Cq_minus_Cp']['mean']),('Mean E',lambda v:v['defined']['E']['mean'])])]
    for filename,metrics in figs:
        fig,axes=plt.subplots(1,2,figsize=(10,3.7),sharey=True,layout='constrained')
        for ax,mask,title in zip(axes,masks,['Dynamic Aₜ','Fixed A₀']):
            for label,fn in metrics:
                ax.plot(steps,[fn(data['sets'][mask][s]) for s in steps],marker='o',label=label)
            ax.axhline(0,color='.6',lw=.7);ax.set_title(title);ax.set_xticks(steps);ax.set_xlabel('Optimizer update');ax.grid(axis='y',alpha=.22)
        axes[0].legend(fontsize=8);fig.savefig(HERE/f'{filename}.png',dpi=160);plt.close(fig)


if __name__=='__main__': main()
