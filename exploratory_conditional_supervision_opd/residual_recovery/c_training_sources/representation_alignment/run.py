import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.stats import spearmanr
from transformers import AutoModelForCausalLM

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'structure_profile'))
from measure_structure import data,predict,auc

@torch.inference_mode()
def run():
    t=np.load(here.parent/'targets.npz')['targets']
    res=np.load(here.parent/'responses.npz')
    grid=np.where(t[:,4]>0)[0]
    own=res['self_grid'][:,1]
    pos=grid[own<0]
    y=(res['trajectory'][pos,1]>0).astype(float)
    gain=res['trajectory'][pos,1]-own[own<0]
    q=t[pos,0].astype(int)
    assert len(q)==439 and y.sum()==211
    cap=data.load()
    model=AutoModelForCausalLM.from_pretrained(data.MODEL,dtype=torch.float32,
              attn_implementation='sdpa',local_files_only=True).eval()
    x=np.zeros((len(q),6))
    checks=[]
    for row in cap:
        Q=row['q']; idx=np.where(q==Q)[0]
        if not len(idx): continue
        donor_ids=row['ids']; lp=row['lp'].float()
        adv=row['c'].float()
        b=adv-lp.softmax(1)*adv.sum(1,keepdim=True)
        assert b.sum(1).abs().max()<1e-5
        h=model.model(row['tok'][None,:],use_cache=False).last_hidden_state[0,row['pred']].contiguous()
        # Confirm hidden positions and output head against the captured native BF16 top16 margins.
        sample=torch.arange(0,len(h),64)
        logits=torch.einsum('sd,skd->sk',h[sample],model.lm_head.weight[donor_ids[sample].long()])
        err=(logits-logits.mean(1,keepdim=True))-(lp[sample]-lp[sample].mean(1,keepdim=True))
        checks.append(float(err.abs().mean()))
        times=t[pos[idx],1].astype(int)
        kernels=(h[times]@h.T/h.shape[1]).numpy()
        rng=np.random.default_rng(42+Q)
        for m,k in enumerate(idx):
            _,at,ti,tj,_,a,c=t[pos[k]]
            at,ti,tj=map(int,(at,ti,tj))
            ui=(donor_ids[at]==ti).nonzero().item(); uj=(donor_ids[at]==tj).nonzero().item()
            gap=(row['lq'][at,ui]-row['lq'][at,uj])-(lp[at,ui]-lp[at,uj])
            v=((b*(donor_ids==ti)).sum(1)-(b*(donor_ids==tj)).sum(1)).numpy()
            keep=np.arange(len(v))!=at
            v=v[keep]; weights=kernels[m,keep].astype(float)
            x[k]=[-c,a,float(gap),v.mean(),np.mean(weights*v),np.mean(rng.permutation(weights)*v)]
        print('prompt',Q,'of 64',flush=True)
    np.savez_compressed(here/'scores.npz',target_row=pos,q=q,x=x,y=y,trajectory_minus_self=gain,
                        prompt_hidden_logit_checks=checks)
    assert np.isfinite(x).all()
    folds=np.zeros(64,dtype=int);folds[np.random.default_rng(42).permutation(64)]=np.arange(64)%5
    arms={'local':[0,1,2],'constant':[0,1,2,3],'representation':[0,1,2,3,4],
          'shuffled':[0,1,2,3,5]}
    preds={name:predict(x[:,cols],y,q,folds) for name,cols in arms.items()}
    preds.update(raw_rep=x[:,4],raw_constant=x[:,3],raw_shuffled=x[:,5])
    prompts,inv=np.unique(q,return_inverse=True)
    counts=np.random.default_rng(42).multinomial(len(prompts),np.full(len(prompts),1/len(prompts)),size=2000)
    series={n:np.r_[auc(y,p,np.ones(len(q))),[auc(y,p,w[inv]) for w in counts]] for n,p in preds.items()}
    def pack(a):return [a[0],*np.quantile(a[1:],[.025,.975])]
    def digest(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
    out=dict(n=len(q),positive=int(y.sum()),prompts=len(prompts),auc={n:pack(a) for n,a in series.items()},
           representation_minus_constant=pack(series['representation']-series['constant']),
           representation_minus_shuffled=pack(series['representation']-series['shuffled']),
           signed_score_positive=int((x[:,4]>0).sum()),
           flipped_if_positive=int(y[x[:,4]>0].sum()),flipped_if_nonpositive=int(y[x[:,4]<=0].sum()),
           spearman_actual_increment=float(spearmanr(gain,x[:,4]).statistic),
           mean_abs_native_margin_centered=float(np.mean(checks)),max_prompt_mean_abs=float(max(checks)),
           inputs={p.name:digest(p) for p in [data.MODEL/'model.safetensors',here.parent/'targets.npz',here.parent/'responses.npz']})
    (here/'results.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
