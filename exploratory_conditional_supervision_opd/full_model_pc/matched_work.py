"""Three useful backward passes on the same prefixes charged to signed P+C."""
import json
import math
import sys
import time
import torch
from objectives import CACHE,HERE,S0,clipped,components,gap,load_model,norm,point,project


def main(stage):
    torch.set_float32_matmul_precision('highest')
    rows=torch.load(CACHE/(stage+'.pt'))
    model=load_model(stage)
    params=list(model.parameters())
    use_gpu=torch.cuda.mem_get_info()[0] > 27*(1<<30)
    original=[p.detach().clone() if use_gpu else p.detach().cpu() for p in params]
    for r in rows:
        for k in ('ids','old','lp','t','lq'):
            r[k]=r[k].cuda()
        old=r['old']
        r['pairs']=torch.triu((old[:,:,None]-old[:,None,:]).abs()<=math.log(1.10),diagonal=1).nonzero()
        r['e']=gap(project(r['t'].double()-old,old.double()),r)
        r['a']=r['lp'].softmax(-1)*(r['lq']-r['lp'])
        mass,ent,_=components(r['lp'],r['a'])
        r['f']=(mass+ent).float()
    out={}
    for kind in ('A','C'):
        with torch.no_grad():
            for p,b in zip(params,original):
                p.copy_(b)
        steps=[]
        seconds=[]
        for start,scale in [(0,.25),(0,.25),(8,.5)]:
            begin=time.monotonic()
            model.zero_grad(set_to_none=True)
            for r in rows[start:start+8]:
                lp,d=point(model,r)
                if kind=='A':
                    adv=lp.detach().softmax(-1)*(r['lq']-lp.detach())
                    obj=(adv*lp).sum(-1).mean()
                else:
                    obj=(d*(r['e']-d.detach())).mean()
                (obj/8).backward()
            magnitude=norm([p.grad for p in params])
            sq=0.
            with torch.no_grad():
                for p in params:
                    before=p.clone()
                    p.add_(p.grad,alpha=scale*S0/magnitude)
                    sq+=float(torch.linalg.vector_norm(p-before))**2
            steps.append(math.sqrt(sq))
            seconds.append(time.monotonic()-begin)
        model.zero_grad(set_to_none=True)
        scores=[]
        with torch.no_grad():
            net=math.sqrt(sum(float(torch.linalg.vector_norm(p-b.to(p.device)))**2 for p,b in zip(params,original)))
            for r in rows[24:]:
                lp,d=point(model,r)
                scores.append([float(((2*r['e']-d)*d).mean())]+[
                    float((clipped(lp.double()-r['lp'],r[g])-r[g]).sum(-1).mean()) for g in ('a','f')])
        assert abs(sum(steps)-S0)<1e-5
        out[kind]=dict(net=net,path=sum(steps),steps=steps,values=scores,seconds=seconds,
                       question_backwards=24,tokens=sum(len(r['prompt'])+23 for r in rows[:8]*2+rows[8:16]))
    (HERE/(stage+'_work.json')).write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    main(sys.argv[1])
