import json
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parent
KS=[4,8,16,64]
LABELS=['真实学生','头部均匀','长尾均匀','仅集合及组间质量','跨题学生','全词表均匀']
def analyze(g):
    frames=[np.load(D/f'fits_{g}_{f}.npz') for f in (0,1)]
    rows=np.concatenate([f['rows'] for f in frames])
    columns=frames[0]['columns'].tolist()
    methods=frames[0]['methods'].tolist()
    assert len(rows)==160*3*6*4 and np.isfinite(rows).all()
    def col(k):return columns.index(k)
    donors=json.loads((D/f'donors_{g}.json').read_text())
    id2prompt={r['i']:r['prompt'] for r in donors}
    failrows=[dict(zip(columns,v.tolist())) for v in rows if not v[col('converged')]]
    out={'failures':failrows}
    for sec in ('primary','start'):
        chunk=rows[(rows[:,1]!=0) if sec=='primary' else (rows[:,1]==0)]
        keys=sorted(set((int(a),int(b)) for a,b in chunk[:,:2]))
        prompts=np.array([id2prompt[i] for i,_ in keys])
        names=sorted(set(prompts))
        idx=np.random.default_rng(20261208).integers(len(names),size=(10000,len(names)))
        def boot(a):
            sums=np.array([a[prompts==n].sum() for n in names])
            return sums[idx].sum(1)
        vals={}
        result={}
        baseline=None
        for j,m in enumerate(methods):
            result[m]={}
            for k in KS:
                raw=chunk[(chunk[:,3]==j)&(chunk[:,4]==k)]
                raw=raw[np.lexsort((raw[:,1],raw[:,0],raw[:,2]))].reshape(3,len(keys),-1)
                assert np.all(raw[:,:,:2]==np.asarray(keys))
                avg=raw.mean(0)
                base=raw[0,:,col('baseline')]
                if baseline is None:baseline=base
                assert np.array_equal(baseline,base)
                final=avg[:,col('final')]
                vals[m,k]=final
                rec=1-final[base>0]/base[base>0]
                z={'initial':avg[:,col('initial')].mean(),'final':final.mean(),'E':1-final.sum()/base.sum(),
                   'E_ci':np.quantile(1-boot(final)/boot(base),[.025,.975]).tolist(),
                   'final_ci':np.quantile(boot(final)/boot(np.ones_like(final)),[.025,.975]).tolist(),
                   'recovery_p10_25_50_75_90':np.quantile(rec,[.1,.25,.5,.75,.9]).tolist(),
                   'remaining_mass_head_tail':avg[:,8:11].mean(0).tolist(),'failures':int((raw[:,:,col('converged')]==0).sum()),
                   'seed_final':raw[:,:,col('final')].mean(1).tolist()}
                result[m][k]=z
        def paired(a,b):
            return dict(delta=a.mean()-b.mean(),ci=np.quantile(boot(a-b)/boot(np.ones_like(base)),[.025,.975]).tolist())
        comparisons={str(k):{f'{m}-P1':paired(vals[m,k],vals['P1',k]) for m in methods[1:]} for k in KS}
        for k in KS:comparisons[str(k)]['P2-P3']=paired(vals['P2',k],vals['P3',k])
        sel=[r for r in donors if (r['index']!=0)==(sec=='primary')]
        assert all(r['prompt']!=r['donor_prompt'] for r in sel)
        out[sec]=dict(n=len(keys),prompts=len(names),original=base.mean(),fits=result,paired_KL=comparisons,
            donor_abs_depth_gap=np.quantile([abs(r['position']-r['donor_position']) for r in sel],[.5,.9,1]).tolist(),
            donor_abs_entropy_gap=np.quantile([abs(r['Hp']-r['donor_Hp']) for r in sel],[.5,.9,1]).tolist())
    return out
if __name__=='__main__':
    (D/'results.json').write_text(json.dumps({g:analyze(g) for g in ('Math','WildChat')},ensure_ascii=False)+'\n')
