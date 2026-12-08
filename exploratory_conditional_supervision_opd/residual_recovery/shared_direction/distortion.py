"""Relate trained behavior to C's reconstructed preferences and G's randomized gradients."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from packets import HERE,HIGH,readcsv
from summarize import bootstrap
sys.path.insert(0,str(HERE.parents[1]))
sys.path.insert(0,str(HERE.parents[1]/'mechanism'))
from objective import uniform_head,basis_rows,moments,reconstruct
from directions import noise
sys.path.insert(0,str(HIGH.parent/'context_reversals'))
from analyze import estimates,packed,shifts,summands

TABLE=Path('/mnt/data3/ForkAudit/teacher-shift-subspace/audit_Gaussian_11.pt')
METRICS=('strict','opposite','final','raw_recovery','adjusted_recovery')
def main():
    base=np.load(HERE/'events_Base.npz'); teacher=np.load(HERE/'events_Teacher.npz')
    state=base['state']
    np.testing.assert_array_equal(state,teacher['state'])
    archive=np.load(HIGH/'candidate_scores.npz')
    ids=archive['ids'][state];meta=archive['meta'][state]
    data={a:{'fp32':archive[a][state]} for a in ('Base','Teacher','A','F','M')}
    for arm in 'CGR':
        ck=np.load(HERE/f'checkpoint_{arm}.npz')
        np.testing.assert_array_equal(state,ck['state'])
        data[arm]={'fp32':ck['pairs']}
    lp=torch.tensor(base['lp'],device='cuda'); lq=torch.tensor(teacher['lp'],device='cuda')
    # Match the frozen candidate coordinates to the independent parent scoring pass.
    for x,arm in [(lp,'Base'),(lq,'Teacher')]:
        v=x[:,:16].cpu().numpy()
        z=data[arm]['fp32'].astype(float)
        assert abs((v-v.mean(1,keepdims=True))-(z-z.mean(1,keepdims=True))).max()<.001
    w=lp[:,:16].softmax(1);p=lp[:,:16].exp()
    basis=basis_rows(torch.load(TABLE,map_location='cuda'),torch.tensor(ids,device='cuda').long(),8)
    fit,err,iterations=reconstruct(uniform_head(lp),basis,moments(basis,lq))
    assert err.max()<1e-9
    a=w*(lq[:,:16]-lp[:,:16]);c=w*(fit[:,:16]-lp[:,:16])
    names=json.loads((HIGH/'results.json').read_text())['questions']
    lookup={(names[q],src,depth):i for i,(q,src,depth,_) in enumerate(meta)}
    records=readcsv(HIGH/'matches_5pct.csv')
    s=np.array([lookup[r['qid'],int(r['archive']),int(r['depth'])] for r in records])
    def rank(key):
        hits=ids[s]==np.array([int(r[key]) for r in records])[:,None]
        assert np.all(hits.sum(1)==1)
        return hits.argmax(1)
    i,j=rank('lo'),rank('hi')
    sc=shifts(data,dict(s=s,i=i,j=j),'fp32')
    stat=summands(sc,np.arange(0,len(s),2),np.arange(1,len(s),2))
    orient=np.sign(sc['Teacher'][1])
    def gap(z):
        v=z.cpu().numpy()
        return ((v[s,i]-v[s,j])*orient).reshape(-1,2)
    def instruction(v):return gap(v-p*v.sum(1,keepdim=True))
    ua,uc=instruction(a),instruction(c)
    eligible=(ua>0).all(1)
    assert eligible.sum()==3720
    fit_direction=gap(fit)
    c_correct=(fit_direction>0).sum(1)
    c_support=(uc>0).sum(1)
    seeds=list(range(20261208,20261224));grads=[]
    for seed in seeds:
        gen=torch.Generator(device='cuda').manual_seed(seed)
        g=noise(a,c,lp,gen)[0]
        grads.append(instruction(g))
    ug=np.stack(grads)
    masks={}
    for k in (0,1,2):
        masks[f'C_target_correct_{k}']=(c_correct==k)[None,:]
        masks[f'C_local_support_{k}']=(eligible&(c_support==k))[None,:]
    masks['C_local_strong_0']=(eligible&((uc < -1e-6)&(-uc>=.10*ua)).all(1))[None,:]
    masks['G_local_support_0']=eligible[None,:]&((ug>0).sum(2)==0)
    masks['C_support_2_G_loses_support']=(eligible&(c_support==2))[None,:]&((ug>0).sum(2)<2)
    qs=np.sort(meta[s,0].reshape(-1,2),axis=1)
    unique,group=np.unique(qs,axis=0,return_inverse=True)
    counts=bootstrap()
    bw=np.vstack([np.ones(len(unique)),counts[:,unique[:,0]]*counts[:,unique[:,1]]])
    out={}
    for key,sel in masks.items():
        freq=sel.mean(0)
        keep=freq>0
        if not keep.any():
            out[key]={'sum_weights':0};continue
        draws={}
        for arm,v in stat.items():
            entries={m:np.bincount(group,weights=x*freq,minlength=len(unique)) for m,x in v.items()}
            entries['count']=np.bincount(group,weights=freq,minlength=len(unique))
            draws[arm]=estimates(entries,bw)
        focal=key[0] if not key.startswith('C_support_2_G') else 'G'
        single=[float(stat[focal]['strict'][mask].mean()) for mask in sel if mask.any()]
        out[key]=dict(sum_weights=float(freq.sum()),distinct_matches=int(keep.sum()),questions=len(np.unique(qs[keep])),
            dyads=len(np.unique(qs[keep],axis=0)),per_draw_n=[int(v.sum()) for v in sel],
            per_draw_focal_strict=single,arms={arm:{k:packed(v[k]) for k in METRICS} for arm,v in draws.items()},
            paired={focal+'-'+other:{k:packed(draws[focal][k]-draws[other][k]) for k in METRICS}
                    for other in ('A','M','F')})
        if key=='C_local_support_0':
            out[key]['opposed_C_over_A_quartiles']=np.quantile((-uc/ua)[keep],[.25,.5,.75]).tolist()
        if key=='C_target_correct_0':
            out[key]['teacher_oriented_C_target_gap_quartiles']=np.quantile(fit_direction[keep],[.25,.5,.75]).tolist()
    np.savez_compressed(HERE/'local_distortion.npz',parent_match=np.arange(len(eligible)),signed_A=ua,signed_C=uc,
        C_target_oriented_gap=fit_direction,signed_G=ug,seeds=seeds)
    result=dict(strata=out,reconstruction_max_moment_residual=float(err.max()),max_iter=int(iterations.max()),
        basis_sha256=hashlib.sha256(TABLE.read_bytes()).hexdigest(),G_seeds=seeds)
    (HERE/'distortion.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
