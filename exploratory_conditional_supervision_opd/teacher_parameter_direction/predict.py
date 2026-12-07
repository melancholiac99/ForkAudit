"""Forward-mode AD of fixed token log probabilities, with centered-difference checks."""
import argparse
import json
from pathlib import Path
import torch
from torch.func import functional_call
from torch.autograd import forward_ad
from safetensors import safe_open
from transformers import AutoModelForCausalLM
from launch import HERE, VOL, WORK

@torch.no_grad()
def main(gpu):
    torch.cuda.set_device(gpu)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    base=VOL/'selfrl-opd'
    model=AutoModelForCausalLM.from_pretrained(base/'student',dtype=torch.float32,attn_implementation='eager').eval().cuda()
    weights=dict(model.named_parameters())
    direction={}
    control={}
    rng=torch.Generator(device='cuda').manual_seed(41207)
    with safe_open(base/'teacher/model.safetensors',framework='pt') as f:
        assert set(f.keys())==set(weights)
        for key,p in weights.items():
            target=f.get_tensor(key).to(p)
            delta=target-p
            direction[key]=delta
            torch.testing.assert_close(p+delta,target,rtol=2e-6,atol=2e-8)
            del target
            rand=torch.randn(p.shape,dtype=p.dtype,device=p.device,generator=rng)
            # FP64 norm accumulation, no global memory copy of all parameters.
            rand.mul_(torch.linalg.vector_norm(delta,dtype=torch.double)/torch.linalg.vector_norm(rand,dtype=torch.double))
            control[key]=rand
    batch=torch.load(WORK/'batch.pt',map_location='cpu')
    def score(params, inputs, pos, rows, ids):
        # Supply an explicit 4D causal mask to avoid differentiating mask construction.
        T=inputs.shape[1]
        mask=torch.full((1,1,T,T),torch.finfo(torch.float32).min,device='cuda').triu_(1)
        params_body={k[6:]:p for k,p in params.items() if k.startswith('model.')}
        hidden=functional_call(model.model,params_body,(),dict(input_ids=inputs,position_ids=pos,
                               attention_mask=mask,use_cache=False))[0][0,rows]
        out=[]
        for hs,ix in zip(hidden.split(64),ids.split(64),strict=True):
            logits=hs@params['lm_head.weight'].T
            out.append(logits.log_softmax(-1).gather(1,ix))
        return torch.cat(out)
    for i in range(gpu,len(batch['input_ids']),4):
        output=WORK/f'pred-{i}.pt'
        if output.exists() and not (i in (0,1) and len(torch.load(output).get('fd_relative_error',{}))<3):continue
        mask=batch['attention_mask'][i].bool()
        valid=batch['response_mask'][i].bool()
        start=len(mask)-len(valid)
        rows=(mask.cumsum(0)[start:][valid]-2).cuda()
        inputs=batch['input_ids'][i][mask][None].cuda()
        pos=batch['position_ids'][i][mask][None].cuda()
        ids=batch['student_top_k_ids'][i][valid].long().cuda()
        assert rows.min()>=0 and torch.equal(pos[0],torch.arange(inputs.shape[1],device='cuda'))
        args=(inputs,pos,rows,ids)
        def shifted(alpha):
            p={k:torch.add(t,direction[k],alpha=alpha) for k,t in weights.items()}
            return score(p,*args)
        res={}
        for key,tangent in [('teacher',direction),('random',control)]:
            with forward_ad.dual_level():
                p={k:forward_ad.make_dual(t,tangent[k]) for k,t in weights.items()}
                dual=score(p,*args)
                primal,pred=forward_ad.unpack_dual(dual)
                res[key]=pred.cpu()
                if key=='teacher':res['base']=primal.cpu()
            del p,dual
        res['endpoint']=shifted(1.).cpu()
        if i in (0,1):
            checks={}
            for h in (1/64,1/128,1/256):
                fd=((shifted(h).double()-shifted(-h).double())/(2*h)).cpu()
                checks[str(h)]=((fd-res['teacher']).norm()/res['teacher'].double().norm()).item()
            assert max(list(checks.values())[-2:])<0.01,checks
            res['fd_relative_error']=checks
        assert all(torch.isfinite(v).all() for v in res.values() if torch.is_tensor(v))
        res['delta_norm']=sum(torch.linalg.vector_norm(v,dtype=torch.double).item()**2 for v in direction.values())**0.5 if i<4 else None
        torch.save(res,output.with_suffix('.partial'))
        output.with_suffix('.partial').replace(output)
        print(i,len(ids),flush=True)
if __name__=='__main__':
    import sys
    main(int(sys.argv[1]))
