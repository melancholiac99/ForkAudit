"""Validate disjoint interventions and summarize finite improvements on untouched questions."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def coverage(z,pairs):
    a,f,n=pairs.T
    ids=z['ids']
    sz=z['budget']
    idx=np.full(len(sz),-1)
    idx[ids]=np.arange(len(ids))
    assert len(np.unique(pairs))==pairs.size and (idx[pairs]>=0).all()
    ca,cf,cn=z['cosine'][idx[pairs]].T
    assert (abs(ca-cf)>=.2).all() and (abs(ca-cn)<=.05).all()
    for data in (z['count'][ids],z['cover'].sum(0)[ids],z['energy']):
        u,v,w=data[idx[pairs]].T
        assert ((v/u>=.5)&(v/u<=2)&(w/u>=.5)&(w/u<=2)).all()
    df,dn=sz[f]-sz[a],sz[n]-sz[a]
    assert ((df/dn>=.8-1e-10)&(df/dn<=1.25+1e-10)).all()
    dose=2*np.minimum(df**2,dn**2)
    return dict(eligible=len(ids),triples=len(pairs),eligible_share=sum(sz[ids]**2)/sum(sz**2),
                far_row_energy=sum(sz[np.r_[a,f]]**2)/sum(sz**2),
                near_row_energy=sum(sz[np.r_[a,n]]**2)/sum(sz**2),
                top_ten_dose_share=sum(sorted(dose,reverse=True)[:10])/sum(dose),
                exact_change_energy=sum(dose)/sum(sz**2))


def analyze(raw,indices,draws):
    arms={k:np.asarray(v['gains'])[indices] for k,v in raw['arms'].items()}
    result={'means':{k:x.mean() for k,x in arms.items()}, 'contrasts':{}}
    pairs=[('near','far'),('dose_near','dose_far'),('current','diagonal'),('row','frequency'),
           ('row','adam'),('graft','row'),('row','current')]
    if 'history' in arms:
        pairs.extend([('row','history'),('history','current')])
    for x,y in pairs:
        diff=arms[x]-arms[y]
        result['contrasts'][x+' minus '+y]=[diff.mean(),*np.quantile(diff[draws].mean(1),[.025,.975])]
    return result


def main():
    results={}
    panels={}
    for step,suffix in [(1,'1'),(26,'')]:
        raw=json.loads((HERE/f'finite{suffix}.json').read_text())
        pairs=np.array(json.loads((HERE/f'pairs{suffix}.json').read_text()))
        summary=coverage(np.load(HERE/f'rows{suffix}.npz'),pairs)
        moves={k:v['budget_change_energy'] for k,v in raw['arms'].items()}
        for name in ('dose_far','dose_near'):
            np.testing.assert_allclose(moves[name],summary['exact_change_energy'],rtol=1e-6)
        summary['movement']=moves
        results[str(step)]=summary
        if step==1:
            history=json.loads((HERE.parent/'amplitude_permutation/finite1.json').read_text())
            fold=[[raw['qids'].index(q) for q in f] for f in history['folds']]
            rng=np.random.default_rng(42)
            draws=np.concatenate([rng.choice(f,(10000,len(f))) for f in fold],axis=1)
            panels['Base']=analyze(raw,np.arange(32),draws)
        else:
            draws=np.random.default_rng(42).integers(16,size=(10000,16))
            panels['26 primary']=analyze(raw,np.arange(16,32),draws)
            panels['26 sensitivity']=analyze(raw,np.arange(16),draws)
    results['panels']=panels
    lines=['# Token-row supervision coherence and finite updates','',
           'All comparisons fix the Grafting backbone and the output-head norm. Except for the complete Graft endpoint, the within-row directions are Adam directions. The Base panel contains 32 questions; each step-26 panel contains 16 questions. Values are actual improvements in the frozen full OPD objective.','',
           '|Method|Base|26 primary|26 sensitivity|','|---|---:|---:|---:|']
    for arm in panels['26 primary']['means']:
        lines.append('|'+arm+'|'+ '|'.join(f'{p["means"][arm]:.8f}' if arm in p['means'] else '—' for p in panels.values())+'|')
    lines+=['','|Paired difference [95% question bootstrap]|Base|26 primary|26 sensitivity|','|---|---:|---:|---:|']
    for key in panels['26 primary']['contrasts']:
        vals=[]
        for panel in panels.values():
            v=panel['contrasts'].get(key)
            vals.append('—' if v is None else f'{v[0]:+.8f} [{v[1]:+.8f}, {v[2]:+.8f}]')
        lines.append('|'+key+'|'+'|'.join(vals)+'|')
    lines+=['','|Step|Eligible rows|Matched triples|Eligible head energy|Far / near head energy touched|Top 10 triples share of exact dose|',
            '|---|---:|---:|---:|---:|---:|']
    for k in ('1','26'):
        s=results[k]
        lines.append(f"|{k}|{s['eligible']}|{s['triples']}|{s['eligible_share']:.2%}|{s['far_row_energy']:.2%} / {s['near_row_energy']:.2%}|{s['top_ten_dose_share']:.2%}|")
    lines+=['','Current uses the norm of the summed question gradients. Diagonal takes the square root of the sum of their squared norms, removing signed cross-question inner products before matching the energy over eligible rows. History uses the prior moment, with the same energy constraint. Frequency uses the square root of Top-16 occurrence counts. These comparisons measure sufficiency for one step. They do not establish a unique mechanism or a training algorithm. Intervals condition on the trained model, source batch, and fixed matches.',
            '', 'The registered near/far comparison allows a 1.25 amplitude ratio; dose_near/far is a follow-up equalizing each triple’s parameter movement before FP32 assignment. Base uses the historical donor replay, validated against native moments by fitted scale and relative error (checks1.json).']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (HERE/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
