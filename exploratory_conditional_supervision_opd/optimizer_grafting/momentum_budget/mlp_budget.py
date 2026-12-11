"""Separate MLP share, within-MLP budgets and within-complement budgets."""
import itertools,json,math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def budgets(b,names,bits):
    r=np.array([b[k]['graft_radius'] for k in names])
    u=np.array([b[k]['global_radius'] for k in names])
    m=np.array(['.mlp.' in k for k in names])
    out=np.zeros_like(r)
    for mask,f in [(m,bits[1]),(~m,bits[2])]:
        v=(u if f else r)[mask]
        out[mask]=v*(np.linalg.norm((u if bits[0] else r)[mask])/np.linalg.norm(v))
    np.testing.assert_allclose(out@out,r@r,rtol=1e-9)
    return out
def main():
    res={}
    for step,fn in [(1,'base.json'),(25,'results.json')]:
        a=json.loads((HERE/fn).read_text());b=a['blocks']
        p=json.loads((HERE.parent/'block_transfer'/f'step{step}-fixed.json').read_text())
        names=p['blocks'];assert set(names)==set(b)
        assert sorted(q for f in p['folds'] for q in f['source'])==sorted(a['qids'])
        h=np.mean([np.array(f['stats'])[:,0] for f in p['folds']],axis=0)
        r=budgets(b,names,(0,0,0)); u=budgets(b,names,(1,1,1))
        assert not np.any((r==0)&(u!=0))
        unit=np.divide(h,r,out=np.zeros_like(h),where=r>0)
        t=names.index('model.layers.2.mlp.down_proj.weight')
        m=np.array(['.mlp.' in k for k in names])
        fact={''.join(map(str,bits)):float(unit@budgets(b,names,bits)) for bits in itertools.product((0,1),repeat=3)}
        d=unit*(u-r)
        res[step]=dict(first_order=fact,layer2_energy=[float(v[t]**2/(v@v)) for v in [r,u]],
                       mlp_energy=[float(v[m]@v[m]/(v@v)) for v in [r,u]],
                       contributions={k:float(d[mask].sum()) for k,mask in [('layer2_down',np.arange(len(r))==t),('mlp',m),('head',np.array([k=='lm_head.weight' for k in names])),('attention',np.array(['.self_attn.' in k for k in names]))]})
    (HERE/'mlp_first_order.json').write_text(json.dumps(res,indent=2))
    print(json.dumps(res,indent=1))
if __name__=='__main__':main()
