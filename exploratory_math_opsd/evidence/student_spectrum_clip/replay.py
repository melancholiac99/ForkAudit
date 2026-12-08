import argparse
import time

import torch
from common import ARMS, CACHE, HERE, TEMP, inputs, load_model, manifest, write


def row_losses(z, teacher):
    lp = (z.float()/TEMP).log_softmax(-1)
    lq = (teacher.detach().float()/TEMP).log_softmax(-1)
    q = lq.exp()
    mask = q*(lq-lp.detach()) > .05
    terms = q*(lq-lp)
    tail = lq.masked_fill(mask,-torch.inf)
    lm = torch.where(mask.any(-1,keepdim=True),tail.logsumexp(-1,keepdim=True),0.)
    cond = (tail-lm).exp()
    norm_target = (cond*((tail-lm).masked_fill(mask,0.)-lp)).sum(-1)
    return (terms.sum(), terms.masked_fill(mask,0.).sum(), terms.masked_fill(~mask,0.).sum(),
            norm_target.sum(), (terms.sum(-1)*lm.exp().squeeze(-1)).sum())


def run(state, batches):
    refs = manifest()[state]
    base, actor, params = load_model(state)
    for b in batches:
        stamp = HERE/f'replay_{state}_{b}.json'
        saved = CACHE/f'grad_{state}_{b}.pt'
        if stamp.exists() and saved.exists():
            continue
        start = time.monotonic()
        grads = [torch.zeros(sum(p.numel() for p in params.values()), device='cuda') for _ in ARMS]
        count = 0
        for f in inputs(b):
            data = torch.load(f, weights_only=True, map_location='cuda')
            s, t = (data[name+'_prompt_length'] for name in ('student','teacher'))
            valid = data['labels'][:,s:] != -100
            def hidden(name):
                return base.model(input_ids=data[name+'_input_ids'], attention_mask=data[name+'_attention_mask'],use_cache=False)[0]
            with torch.no_grad(), actor.disable_adapter():
                ht = hidden('teacher')[:,t-1:-1][valid]
            hs = hidden('student')[:,s-1:-1][valid]
            dh = [torch.empty_like(hs) for _ in ARMS]
            count += len(hs)
            for j in range(0,len(hs),32):
                sl = slice(j,j+32)
                h = hs[sl].detach().requires_grad_(True)
                losses = row_losses(base.lm_head(h), base.lm_head(ht[sl]).detach())
                for a,loss in enumerate(losses):
                    dh[a][sl] = torch.autograd.grad(loss/(8*len(hs)),h,retain_graph=a+1<len(ARMS))[0]
            for a,coeff in enumerate(dh):
                gg = torch.autograd.grad(hs,list(params.values()),grad_outputs=coeff,retain_graph=a+1<len(ARMS))
                i = 0
                for p in gg:
                    grads[a][i:i+p.numel()].add_(p.flatten())
                    i += p.numel()
            del hs,ht,dh,gg
        gr = torch.stack(grads)
        gram = torch.zeros((len(ARMS),len(ARMS)),dtype=torch.float64,device='cuda')
        for piece in gr.split(500000,dim=1):
            x=piece.double()
            gram += x@x.T
        norms=gram.diag().sqrt()
        observed = dict(removed_to_retained=(norms[2]/norms[1]).item(),
                        retained_removed_cosine=(gram[1,2]/(norms[1]*norms[2])).item())
        ref=refs[b-1]['reference']
        errors={key:obs-ref[key] for key,obs in observed.items()}
        norm_errors={name:norms[i].item()/ref[name]-1 for i,name in enumerate(ARMS[:3])}
        if max(map(abs,norm_errors.values())) > .02 or abs(errors['retained_removed_cosine'])>.02:
            raise ValueError((state,b,observed,errors,norm_errors))
        tmp=saved.with_suffix('.partial')
        torch.save(gr.cpu(),tmp)
        tmp.replace(saved)
        write(stamp,dict(state=state,batch=b,positions=count,arms=ARMS,gram=gram.tolist(),
                         observed=observed,reference=ref,norm_relative_errors=norm_errors,
                         seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated()))
        print('verified',state,b,observed,flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('state');arg.add_argument('batches',type=int,nargs='+')
    args=arg.parse_args()
    run(args.state,args.batches)
