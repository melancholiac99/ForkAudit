import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
EXP=HERE.parents[1]
VOL=Path('/mnt/data3/ForkAudit/fork-branched-opd')
MODEL=VOL/'selfrl-opd/student'
BATCH=Path('/tmp/opd-student-spectrum-ca')
SCORES=VOL/'conditional-supervision/B/smoke/diagnostic_input.pt'
CACHE=Path(os.getenv('OPD_SOURCE_SCRATCH','/dev/shm/opd-c-training-sources'))
CACHE.mkdir(exist_ok=True)
def sha(b): return hashlib.sha256(b).hexdigest()
def save(path,obj):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def load():
    b=torch.load(BATCH/'batch.pt',map_location='cpu')
    arms=torch.load(BATCH/'arms.pt',map_location='cpu')
    co=torch.load(BATCH/'coeff.pt',map_location='cpu')
    ids,lp,lq=torch.load(SCORES,map_location='cpu')
    valid=b['response_mask'].bool()
    assert torch.equal(b['student_top_k_ids'][valid].long(),ids)
    a=arms['A'].float(); c=(a.double()+arms['CA'].double()).float()
    torch.testing.assert_close(a,lp[:,:16].softmax(-1)*(lq[:,:16]-lp[:,:16]),rtol=2e-5,atol=2e-5)
    history=json.loads((EXP/'functional_only/cross_prompt_gradient/results.json').read_text())['split']
    rows=[];start=0
    for i,mask in enumerate(valid):
        n=int(mask.sum());ix=slice(start,start+n);start+=n
        att=b['attention_mask'][i].bool()
        tokens=b['input_ids'][i]
        pm=att[:-mask.numel()]
        prompt=tokens[:-mask.numel()][pm].long().numpy().astype('<i8').tobytes()
        key=sha(b'20261207:'+prompt)
        assert key==history[i]['hash'] and n==history[i]['positions']
        pred=(att.cumsum(0)[-mask.numel():][mask]-2).long()
        assert pred.min()>=0 and bool(torch.all(torch.diff(pred)==1))
        rows.append(dict(q=i,prompt=key,tok=tokens[att].long(),pred=pred,ids=ids[ix],
                  lp=lp[ix,:16],lq=lq[ix,:16],a=a[ix],c=c[ix],
                  coeff=co[sha(tokens.contiguous().numpy().tobytes())]))
    assert start==129979 and len(set(r['prompt'] for r in rows))==64
    return rows

def select():
    ref=json.loads((EXP/'functional_only/student_spectrum/ca_inputs.json').read_text())
    for name,d in ref['file_sha256'].items():
        assert sha((BATCH/name).read_bytes())==d
    all_pairs=[];fingerprints={}
    for x in load():
        p=x['lp'].double().exp()
        ga=x['a']-p*x['a'].double().sum(1,keepdim=True)
        gc=x['c']-p*x['c'].double().sum(1,keepdim=True)
        grid=set(np.rint(np.linspace(0,len(p)-1,64)).astype(int).tolist())
        i,j=torch.triu_indices(16,16,1)
        teacher=x['lq'][:,i]-x['lq'][:,j]
        s=teacher.sign()
        sa=(ga[:,i]-ga[:,j])*s
        sc=(gc[:,i]-gc[:,j])*s
        elig=(teacher.abs()>np.log(1.25))&(p[:,i]>=.05)&(p[:,j]>=.05)&(sa>0)&(sc<0)
        for t,k in elig.nonzero().tolist():
            u,v=int(i[k]),int(j[k])
            if s[t,k]<0:u,v=v,u
            all_pairs.append((x['q'],t,int(x['ids'][t,u]),int(x['ids'][t,v]),t in grid,float(sa[t,k]),float(sc[t,k])))
        fingerprints[x['q']]=x['prompt']
    np.savez_compressed(HERE/'targets.npz',targets=np.array(all_pairs))
    save(HERE/'inputs.json',dict(capture=ref['file_sha256'],scores=sha(SCORES.read_bytes()),prompts=fingerprints,
         n=len(all_pairs),grid=sum(x[4] for x in all_pairs)))
    print(len(all_pairs),sum(x[4] for x in all_pairs),flush=True)
if __name__=='__main__': select()
