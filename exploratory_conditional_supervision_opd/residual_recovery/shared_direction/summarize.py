"""Signed, additive behavioral responses, conditional on the fixed models and probes."""
import argparse
import importlib.util
import json
import numpy as np
import torch
from packets import HERE,HIGH,readcsv

spec=importlib.util.spec_from_file_location('residual_analysis',HERE.parent/'analyze.py')
res=importlib.util.module_from_spec(spec)
spec.loader.exec_module(res)



def packed(x):
    return dict(value=float(x[0]),ci95=np.quantile(x[1:],[.025,.975]).tolist())


def ratios(par,full):
    if np.quantile(full[1:],.025)<=0:
        return None
    valid=full!=0
    return {**packed(par[valid]/full[valid]),'valid_replicates':int(valid[1:].sum()),
            'nonpositive_replicates':int((full[1:]<=0).sum())}


def stats(x,groups,weights):
    sums=np.bincount(groups,weights=x)
    totals=weights@sums
    return totals/(weights@np.bincount(groups))


def bootstrap():
    draw=np.random.default_rng(20261124).integers(0,32,(10000,32))
    return np.stack([(draw==i).sum(1) for i in range(32)],axis=1)


def pairs_summary(z,directions,geometry,candidates,counts,arm):
    meta=candidates['meta']
    names=json.loads((HIGH/'results.json').read_text())['questions']
    lookup={(names[int(q)],int(src),int(dep)):i for i,(q,src,dep,_) in enumerate(meta)}
    events=readcsv(HIGH/'matches_5pct.csv')
    groups=readcsv(HIGH/'local_support/per_match.csv')
    assert len(groups)*2==len(events)
    state=np.array([lookup[(r['qid'],int(r['archive']),int(r['depth']))] for r in events])
    def rank(key):
        eligible=candidates['ids'][state]==np.array([int(r[key]) for r in events])[:,None]
        assert (eligible.sum(1)==1).all()
        return eligible.argmax(1)
    i,j=rank('lo'),rank('hi')
    def gap(x):
        return (x[state,i]-x[state,j]).reshape(-1,2)
    base=gap(z)
    teacher=gap(candidates['Teacher'])
    np.testing.assert_allclose(base.ravel(),[float(r['base_gap']) for r in events],atol=5e-6)
    assert ((teacher-base)[:,0]>0).all() and ((teacher-base)[:,1]<0).all()
    ident=candidates['ids'][state[::2],i[::2]].astype(np.int64)*200000+candidates['ids'][state[::2],j[::2]].astype(np.int64)
    weights=np.exp(z-z.max(1,keepdims=True));weights/=weights.sum(1,keepdims=True)
    centered=z-(weights*z).sum(1,keepdims=True)
    var=(weights*centered**2).sum(1,keepdims=True)
    def adjusted(v):
        vc=v-(weights*v).sum(1,keepdims=True)
        beta=(weights*vc*centered).sum(1)/var.ravel()
        return vc-beta[:,None]*centered
    selected=np.array([r['A_both_support']=='1' and r['F_n_support']=='0' for r in groups])
    strong=np.array([r['clear_opposition']=='1' for r in groups])
    assert selected.sum()==748 and strong.sum()==29
    qs=meta[state,0].reshape(-1,2)
    output={}
    per={}
    for k,v in directions.items():
        raw=gap(v)
        adjust=gap(adjusted(v))
        per[k]={'signed':(raw[:,0]-raw[:,1])/2,'temperature_control':(adjust[:,0]-adjust[:,1])/2,
                'both':(raw[:,0]>0)&(raw[:,1]<0),'both_wrong':(raw[:,0]<0)&(raw[:,1]>0)}
    for k in ('signed','temperature_control'):
        np.testing.assert_allclose(per['parallel'][k]+per['perp'][k],per[arm][k],atol=1e-10)
    for title,mask in [('primary',selected),('all',np.ones_like(selected)),('strong',strong)]:
        dyads,index=np.unique(np.sort(qs[mask],axis=1),axis=0,return_inverse=True)
        freq,idx,rep=np.unique(ident[mask],return_inverse=True,return_counts=True)
        w=np.vstack([np.ones(len(dyads)),counts[:,dyads[:,0]]*counts[:,dyads[:,1]]])
        out=dict(matches=int(mask.sum()),dyads=len(dyads),questions=len(np.unique(qs[mask])),identities=len(freq),signals={})
        for suffix in ('0','1',''):
            samples={}
            summary={}
            for a in (arm,'parallel','perp','A'):
                key=a+suffix
                vec=per[key]
                d={m:stats(v[mask],index,w) for m,v in vec.items()}
                samples[a]=d
                summary[a]={m:packed(v) for m,v in d.items()}
                summary[a]['norm']=geometry[key]['norm']
                summary[a]['signed_per_norm']=packed(d['signed']/geometry[key]['norm'])
                summary[a]['identity_balanced_signed']=float(np.average(vec['signed'][mask],weights=1/rep[idx]))
            diff=samples['parallel']['signed']-samples['perp']['signed']
            summary['axis_minus_outside']=packed(diff)
            summary['unit_axis_minus_unit_outside']=packed(samples['parallel']['signed']/geometry['parallel'+suffix]['norm']
                                                           -samples['perp']['signed']/geometry['perp'+suffix]['norm'])
            summary['axis_share']=ratios(samples['parallel']['signed'],samples[arm]['signed'])
            out['signals'][suffix or 'sum']=summary
        output[title]=out
    np.savez_compressed(HERE/('paired_contributions.npz' if arm=='F' else f'paired_contributions_{arm}.npz'),parent_match=np.arange(len(groups)),primary=selected,strong=strong,
                        **{k+'_'+m:v for k,entry in per.items() for m,v in entry.items()})
    return output


def residual_summary(dirs,counts,arm):
    with np.load(HERE.parent/'Base.npz') as b,np.load(HERE.parent/'Teacher.npz') as t:
        z,q=[torch.tensor(v['fp32'],dtype=torch.float64) for v in (b,t)]
        lp=z-torch.tensor(b['fp32_logZ']).unsqueeze(-1)
        lq=q-torch.tensor(t['fp32_logZ']).unsqueeze(-1)
    targets=res.raw_targets(z,q,lp,lq,z.softmax(-1))[:2]
    w=np.vstack([np.ones(32),counts])
    out={}
    for tag,target in zip(('raw_r','residualized_r'),targets):
        v=target.numpy()
        denom=w@np.sum(v*v,axis=(1,2))
        draws={k:w@np.sum(v*x.reshape(v.shape),axis=(1,2))/denom for k,x in dirs.items()}
        np.testing.assert_allclose(draws['parallel']+draws['perp'],draws[arm],atol=1e-10)
        out[tag]={k:packed(x) for k,x in draws.items()}
        out[tag]['axis_share']=ratios(draws['parallel'],draws[arm])
    return out


def main(arm):
    torch.set_num_threads(1)
    geo=json.loads((HERE/('geometry.json' if arm=='F' else f'geometry_{arm}.json')).read_text())['vectors']
    files={a:np.load(HERE/(a+'.npz')) for a in ('A0','A1',arm+'0',arm+'1')}
    state=files['A0']['state']
    for f in files.values():
        np.testing.assert_array_equal(f['state'],state)
    data=np.load(HIGH/'candidate_scores.npz')
    candidates={k:data[k][state] for k in ('meta','ids','Base','Teacher')}
    counts=bootstrap()
    results={}
    for key in ('pairs','residual'):
        source=np.stack([f[key] for f in files.values()]).astype(float)
        dirs={k:np.tensordot(v['coeff'],source,axes=1) for k,v in geo.items()}
        results[key]=pairs_summary(candidates['Base'].astype(float),dirs,geo,candidates,counts,arm) if key=='pairs' else residual_summary(dirs,counts,arm)
    primary=results['pairs']['primary']['signals']
    primary['majority_gate']=bool(primary['sum'][arm]['signed']['ci95'][0]>0 and primary['sum']['axis_minus_outside']['ci95'][0]>0
                           and all(primary[str(i)]['axis_minus_outside']['value']>0 for i in (0,1)))
    (HERE/('results.json' if arm=='F' else f'results_{arm}.json')).write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',nargs='?',default='F',choices=['F','C','G','R']);main(p.parse_args().arm)
