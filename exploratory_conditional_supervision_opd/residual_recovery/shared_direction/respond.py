"""Exact forward-mode AD with causal prefixes and the native, unscaled ascent direction."""
import argparse
import json
import time
import numpy as np
import torch
from torch.func import functional_call
from torch.autograd import forward_ad
from transformers import AutoModelForCausalLM
from packets import HERE,STORE,MODELS,load_direction,prepare


def norm(v):
    return sum(torch.linalg.vector_norm(x,dtype=torch.double).square() for x in v.values()).sqrt().item()


@torch.no_grad()
def run(label):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    start=time.monotonic()
    model=AutoModelForCausalLM.from_pretrained(MODELS['Base'],dtype=torch.float32,attn_implementation='eager').cuda().eval()
    weights=dict(model.named_parameters())
    packets,state=prepare()
    tangent=load_direction(label,weights)
    magnitude=norm(tangent)
    nb=json.loads((HERE.parents[1]/'functional_only/cross_prompt_gradient/results.json').read_text())['folds']
    extra=label[0] in ('C','G','R')
    if extra:
        actual={r['label']:r['norm'] for r in map(json.loads,(STORE/'extra_native.jsonl').read_text().splitlines())}
    expected_norm=actual[label] if extra else nb[int(label[1])]['norms'][label[0]]
    assert abs(magnitude/expected_norm-1)<.01,(magnitude,expected_norm)

    def score(params,packet):
        _,ix,tokens,rows,ids,_=packet
        seq=torch.tensor(tokens,device='cuda')[None]
        n=seq.shape[1]
        kw=dict(input_ids=seq,position_ids=torch.arange(n,device='cuda')[None],attention_mask=torch.full(
            (1,1,n,n),torch.finfo(torch.float32).min,device='cuda').triu_(1),use_cache=False)
        body={k[6:]:v for k,v in params.items() if k.startswith('model.')}
        h=functional_call(model.model,body,(),kw)[0][0,torch.as_tensor(rows,device='cuda')]
        indices=torch.as_tensor(ids,device='cuda').long()
        # Use the actual output-head rows; logit gaps and zero-sum residuals need no logZ.
        return torch.cat([(params['lm_head.weight'][i]*s[:,None,:]).sum(-1)
                          for i,s in zip(indices.split(24),h.split(24),strict=True)])

    def apply(direction,packet):
        with forward_ad.dual_level():
            dual={k:forward_ad.make_dual(v,direction[k]) for k,v in weights.items()}
            primal,jvp=forward_ad.unpack_dual(score(dual,packet))
            return primal.cpu().numpy(),jvp.cpu().numpy()

    result=dict(pairs=np.full((len(state),16),np.nan,np.float32),residual=np.full((2048,16),np.nan,np.float32))
    checks={}
    # First archived residual trajectory, shorter exact prefixes for numeric validation.
    smoke=next(p for p in packets if p[0]=='residual')
    _,pred=apply(tangent,smoke)
    for step in (.001,.0005):
        def shifted(sign):
            par={k:torch.add(v,tangent[k],alpha=sign*step/magnitude) for k,v in weights.items()}
            return score(par,smoke).cpu().numpy().astype(float)
        fd=(shifted(1)-shifted(-1))/(2*step)*magnitude
        center=lambda v:v-v.mean(1,keepdims=True)
        err=np.linalg.norm(center(fd)-center(pred))/np.linalg.norm(center(pred))
        checks[str(step)]=float(err)
        assert err<.03,(label,step,err)
    maxerr=0.
    for number,p in enumerate(packets):
        kind,ix,_,_,_,base=p
        z,d=apply(tangent,p)
        maxerr=max(maxerr,float(np.max(abs((z-z.mean(1,keepdims=True))-(base-base.mean(1,keepdims=True))))))
        result[kind][ix]=d
        if number%24==0: print(label,number,flush=True)
    assert maxerr<.01 and all(np.isfinite(v).all() for v in result.values()),maxerr
    # Independent physical residual tangent check, using both a long and a short packet.
    if label[0]!='A':
        axis=load_direction('A'+str(1-int(label[1])),weights)
        a2=norm(axis)**2
        dot=sum((torch.dot(x.flatten().double(),axis[k].flatten().double()) for k,x in tangent.items())).item()
        c=dot/a2
        tiny=[packets[0],smoke]
        axis_out=[apply(axis,p)[1] for p in tiny]
        for k in tangent: tangent[k].add_(axis[k],alpha=-c)
        residual_norm=norm(tangent)
        residual_dot=sum(torch.dot(x.flatten().double(),axis[k].flatten().double()) for k,x in tangent.items()).item()
        orthogonality=abs(residual_dot)/(a2**.5*residual_norm)
        assert orthogonality<1e-5
        del axis
        if label[0] in ('F','R'):
            assert abs(c*a2**.5/nb[int(label[1])]['axis_projections'][label[0]]-1)<.01
            assert abs(residual_norm/nb[int(label[1])]['residual_norms'][label[0]]-1)<.01
        for p,jaxis in zip(tiny,axis_out):
            jr=apply(tangent,p)[1]
            expected=result[p[0]][p[1]]-c*jaxis
            err=np.linalg.norm(jr-expected)/np.linalg.norm(jr)
            checks['additivity_'+p[0]]=float(err)
            assert err<.01
        checks.update(coefficient=c,axis_norm=a2**.5,perpendicular_norm=residual_norm,
                      relative_orthogonality=orthogonality)
    out=HERE/f'{label}.npz'
    tmp=out.with_suffix('.partial.npz')
    np.savez_compressed(tmp,state=state,**result)
    tmp.replace(out)
    (HERE/f'{label}_checks.json').write_text(json.dumps(dict(norm=magnitude,historical_norm=expected_norm,
        seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),max_centered_logit_diff=maxerr,
        checks=checks),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('label',choices=[a+str(i) for a in 'AFRCG' for i in (0,1)])
    run(parser.parse_args().label)
