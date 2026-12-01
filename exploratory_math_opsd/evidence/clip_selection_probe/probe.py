"""FP64 diagnostics on the original fixed prefixes; run --lane 0..3 on distinct GPUs."""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'orthogonality_probe'))
import importlib.util
spec=importlib.util.spec_from_file_location('orthogonal_reference',HERE.parent/'orthogonality_probe/probe.py')
original=importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
from peft import get_peft_model_state_dict
from safetensors.torch import load_file

frozen = original.frozen
STEPS = original.STEPS
FIELDS = ('step','question','position','token','q','p','log_ratio','element_kl','force','q_rank','p_rank','teacher_first','student_first')


def measure(lq, lp, step, question, offset):
    q, p = lq.exp(), lp.exp()
    ratio = lq-lp
    element = q*ratio
    a = element > .05
    n = a & (ratio < np.log(2.))
    f = a & ~n
    assert torch.equal(n|f,a) and not (n&f).any()
    def mass(x,mask): return (x*mask).sum(-1,keepdim=True)
    qu = mass(q,~a)
    pu = p*(~a)/mass(p,~a)
    rep = qu*(pu*mass(p,a)-p*a)
    neg = qu*p*a
    ti, si = q.argmax(-1), p.argmax(-1)
    runner = p.scatter(1,ti[:,None],-1.).argmax(-1)
    rr = torch.arange(len(p),device=p.device)
    loc, tok = a.nonzero(as_tuple=True)
    # Exact competition ranks. Process selected entries in small slabs.
    def ranks(x):
        chunks = [(x[i] > x[i,j,None]).sum(-1)+1 for i,j in zip(loc.split(16),tok.split(16))]
        return torch.cat(chunks)
    tokens = torch.stack([loc*0+step,loc*0+question,loc+offset,tok,q[loc,tok],p[loc,tok],
                          ratio[loc,tok],element[loc,tok],neg[loc,tok],ranks(q),ranks(p),
                          tok==ti[loc],tok==si[loc]],1)
    cp = 2*p*(p-p.square().sum(-1,keepdim=True))
    pos = {'type': n.any(-1).long()+2*f.any(-1).long(),'shared':ti==si}
    def deriv(label,v):
        pos[label+'_concentration']=(cp*v).sum(-1)
        pos[label+'_margin']=v[rr,ti]-v[rr,runner]
        pos[label+'_teacher_logit']=v[rr,ti]
    def verify(label,x):
        e=x.abs().amax(-1)
        assert torch.isfinite(e).all() and e.max()<2e-12, label
        pos['error_'+label]=e
    pieces = []
    for label,mask in [('near',n),('far',f)]:
        v = qu*(mass(p,mask)*pu-p*mask)
        deriv(label,v)
        pieces.append(v)
    verify('components',sum(pieces)-rep)
    verify('force',qu*(mass(p,n)+mass(p,f))-rep.abs().sum(-1,keepdim=True)/2)
    deriv('rep',rep)
    ds={}
    for label,mask in [('R',a),('full',torch.zeros_like(a)),('N',n),('F',f)]:
        u=~mask
        qm=mass(q,u)
        d=q*u-qm*p
        ds[label]=d
        deriv(label,d)
        pos[label+'_repulsive_half_L1']=(qm*mass(p,mask))[:,0]
        pos[label+'_fit_L1']=(q*u-qm*(p*u/mass(p,u))).abs().sum(-1)
    verify('simulated',ds['N']+ds['F']-ds['R']-ds['full'])
    for label,mask,restored in [('deltaN',n,'F'),('deltaF',f,'N')]:
        ds[label]=q*mask-mass(q,mask)*p
        verify(label,ds[label]-(ds[restored]-ds['R']))
    ref=ds['R']
    refnorm=ref.norm(dim=-1)
    for label,v in ds.items():
        norm=v.norm(dim=-1)
        pos[label+'_L1']=v.abs().sum(-1)
        pos[label+'_L2']=norm
        pos[label+'_cos_R']=torch.where(norm*refnorm>0,(v*ref).sum(-1)/(norm*refnorm),torch.nan)
        pos[label+'_ratio_R']=torch.where(refnorm>0,norm/refnorm,torch.nan)
    return tokens.cpu().numpy(), list(pos), torch.stack(list(pos.values()),1).cpu().numpy()


@torch.inference_mode()
def run(lane):
    ref=frozen.read(HERE.parent/'orthogonality_probe/inputs.json')
    samples={}
    for name,digest in ref['archives'].items():
        path=frozen.CACHE/name
        assert frozen.sha(path)==digest
        if name.startswith('rollouts'):
            for idx,p,_,y in frozen.load(path):
                assert idx not in samples
                samples[idx]=p,y
    ids=sorted(samples)[:100]
    assert ids==ref['questions'] and sum(len(samples[i][1]) for i in ids)==84647
    actor,base,verified=frozen.actors('cuda')
    for k in (25,50,75):
        path=frozen.ROOT/f'run/R/checkpoint-{k}'
        ck=path/'adapter_model.safetensors'
        verified[k]=frozen.sha(ck)
        assert frozen.read(path/'trainer_state.json')['global_step']==k
        actor.load_adapter(str(path),adapter_name=f'step{k}',is_trainable=False)
        actual=get_peft_model_state_dict(actor,adapter_name=f'step{k}',save_embedding_layers=False)
        saved=load_file(str(ck))
        assert actual.keys()==saved.keys() and all(torch.equal(v.cpu(),saved[key]) for key,v in actual.items())
    assert {str(k):v for k,v in verified.items()}==ref['adapters']
    token_parts=[]
    manifests={}
    with gzip.open(HERE/f'questions-{lane}.jsonl.gz','wt') as out:
        for idx in ids[lane::4]:
            prompt,answer=samples[idx]
            paths=[frozen.CACHE/f'features-{idx}.pt',frozen.ROOT/f'run/internalization-v1/teacher/{idx}.pt']
            manifests[idx]=[frozen.sha(x) for x in paths]
            h0=frozen.load(paths[0])['h'].cuda()
            ht=frozen.load(paths[1]).cuda()
            inputs=torch.tensor([prompt+answer],device='cuda')
            for step in STEPS:
                if step:
                    actor.set_adapter(f'step{step}')
                    h=base.model(inputs,attention_mask=torch.ones_like(inputs),use_cache=False).last_hidden_state[0,len(prompt)-1:-1]
                else: h=h0
                assert h.shape==ht.shape and len(h)==len(answer)
                parts=[]
                for j in range(0,len(h),24):
                    def logp(hidden):return (base.lm_head(hidden[j:j+24]).double()/1.1).log_softmax(-1)
                    t,keys,values=measure(logp(ht),logp(h),step,idx,j)
                    token_parts.append(t)
                    parts.append(values)
                rows=np.concatenate(parts)
                for typ in range(4):
                    selected=rows[rows[:,0]==typ]
                    record=dict(step=step,question=idx,type=typ,positions=len(selected))
                    for i,key in enumerate(keys[1:],1):
                        x=selected[:,i]
                        valid=np.isfinite(x)
                        record[key]=[float(x[valid].sum()),int(valid.sum())]
                        if key.startswith('error_'):record[key].append(float(x.max(initial=0)))
                    shared=selected[selected[:,1]==1]
                    record['shared_teacher_logit']=[float(shared[:,keys.index('rep_teacher_logit')].sum()),len(shared)]
                    print(json.dumps(record),file=out)
            print(idx,len(answer),flush=True)
    np.savez_compressed(HERE/f'tokens-{lane}.npz',values=np.concatenate(token_parts),fields=FIELDS)
    (HERE/f'inputs-{lane}.json').write_text(json.dumps(dict(reference=ref,hidden_file_sha256=manifests),indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--lane',type=int,required=True)
    run(parser.parse_args().lane)
