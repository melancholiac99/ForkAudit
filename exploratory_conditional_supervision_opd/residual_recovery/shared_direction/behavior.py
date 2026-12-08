"""Use identical matched rows and question resamples for the seven checkpoint arms."""
import json
import sys
import numpy as np
from packets import HERE,HIGH,readcsv
sys.path.insert(0,str(HIGH.parent/'context_reversals'))
from analyze import shifts,summands,estimates,packed
from summarize import bootstrap


def main():
    with np.load(HIGH/'candidate_scores.npz') as arc:
        state=np.load(HERE/'checkpoint_C.npz')['state']
        meta,ids=arc['meta'][state],arc['ids'][state]
        data={k:{'fp32':arc[k][state]} for k in ('Base','Teacher','A','F','M')}
    for a in 'CGR':
        with np.load(HERE/f'checkpoint_{a}.npz') as f:
            np.testing.assert_array_equal(state,f['state'])
            data[a]={'fp32':f['pairs']}
    names=json.loads((HIGH/'results.json').read_text())['questions']
    lookup={(names[q],s,d):i for i,(q,s,d,_) in enumerate(meta)}
    rows=readcsv(HIGH/'matches_5pct.csv')
    s=np.array([lookup[r['qid'],int(r['archive']),int(r['depth'])] for r in rows])
    def rank(k):
        hits=ids[s]==np.array([int(r[k]) for r in rows])[:,None]
        assert (hits.sum(1)==1).all()
        return hits.argmax(1)
    scores=shifts(data,dict(s=s,i=rank('lo'),j=rank('hi')),'fp32')
    vals=summands(scores,np.arange(0,len(s),2),np.arange(1,len(s),2))
    strata=readcsv(HIGH/'local_support/per_match.csv')
    counts=bootstrap()
    out={}
    primary=np.array([r['A_both_support']=='1' and r['F_n_support']=='0' for r in strata])
    for label,sel in [('primary',primary),('all',np.ones_like(primary)),('strong',np.array([r['clear_opposition']=='1' for r in strata]))]:
        q,index=np.unique(np.sort(meta[s,0].reshape(-1,2)[sel],axis=1),axis=0,return_inverse=True)
        w=np.vstack([np.ones(len(q)),counts[:,q[:,0]]*counts[:,q[:,1]]])
        draws={}
        for a in ('Base','Teacher','A','M','F','C','G','R'):
            entries={k:np.bincount(index,weights=v[sel]) for k,v in vals[a].items()}
            entries['count']=np.bincount(index)
            draws[a]=estimates(entries,w)
        metrics=('strict','opposite','final','raw_recovery','adjusted_recovery')
        out[label]=dict(n=int(sel.sum()),arms={a:{m:packed(v[m]) for m in metrics} for a,v in draws.items()},
                        paired={a+'-'+b:{m:packed(draws[a][m]-draws[b][m]) for m in metrics}
                                for a in 'CGR' for b in ('A','F','M')})
    old=json.loads((HIGH/'local_support/results.json').read_text())['strata']['0']['arms']
    for a in 'AFM':
        for k in metrics:
            np.testing.assert_allclose(out['primary']['arms'][a][k]['ci95'],old[a]['metrics'][k]['ci95'])
    (HERE/'checkpoints.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
