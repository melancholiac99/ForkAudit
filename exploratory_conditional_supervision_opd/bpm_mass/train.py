import argparse
import gc
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM,AutoTokenizer

from common import ROOT,STUDENT,TEACHER,data,design,hash_ids,save,template
from objective import Objective
from optimizer import Adam,archive,weights
from rollout import QUEUE,request


def model(path,device):
    return AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,device_map={'':device},
             attn_implementation='sdpa',local_files_only=True).eval()


class Accumulator:
    def __init__(self,net):
        self.full=[torch.zeros_like(p,dtype=torch.float32) for p in net.parameters()]
        self.delta=None
        self.mode='full'
        self.response_norm=0
        self.reg=[]
        for i,p in enumerate(net.parameters()):
            self.reg.append(p.register_post_accumulate_grad_hook(self.hook(i)))

    def hook(self,i):
        def collect(p):
            g=p.grad.detach().float()
            if self.mode=='delta':
                self.delta[i].add_(g.cpu())
            else:
                self.full[i].add_(g)
            if self.measuring:
                self.response_norm=self.response_norm+g.norm().double().square()
            p.grad=None
        return collect


def prepared(obj,net,teacher,pt,qt,msg,reply):
    aligned=obj.align(reply)
    if aligned is None:return None
    tids,strict=aligned
    if not tids:return None
    tp=template(qt,msg,True)
    sp=template(pt,msg)
    with torch.no_grad():
        inp=torch.tensor([tp+tids],device='cuda:1')
        h=teacher.model(inp,use_cache=False).last_hidden_state[0,len(tp)-1:]
        assert len(h)==len(tids)+1
    inp=torch.tensor([sp+reply[:-1]],device='cuda:0')
    hs=net.model(inp,use_cache=False).last_hidden_state[0,len(sp)-1:]
    z=net.lm_head(hs).float()
    return z,hs.detach(),h,tids,strict


def local(obj,arm,logits,reply,tids,h,strict):
    z=logits.detach().requires_grad_()
    loss,count=obj.loss(arm,z,reply,tids,h,strict)
    g,=torch.autograd.grad(loss,z)
    if not torch.isfinite(g).all() or not torch.isfinite(loss):raise ArithmeticError('nonfinite objective')
    return g,loss.item(),count


def diagnostic(acc,stats,n,net):
    # Use the exact AdamW first-step expression, with independent global clipping.
    norm=[0.,0.,0.]
    for x,d in zip(acc.full,acc.delta):
        for a,b in zip(x.flatten().split(2**21),d.flatten().split(2**21)):
            a=a.double()/n;b=b.to(a.device,torch.float64)/n
            for i,v in enumerate((a,a-b,b)):
                norm[i]+=v.square().sum().item()
    clip=[min(1.,1/(v**.5+1e-6)) for v in norm[:2]]
    update=[0.,0.]
    for w,x,d in zip(net.parameters(),acc.full,acc.delta):
        for weight,a,b in zip(w.detach().flatten().split(2**21),x.flatten().split(2**21),d.flatten().split(2**21)):
            a=a.double()/n;b=b.to(a.device,torch.float64)/n
            y=(a-b)*clip[1]; x1=a*clip[0]
            yd=y/(y.abs()+1e-8);xd=x1/(x1.abs()+1e-8)
            update[0]+=(xd+.01*weight.double()).square().sum().item()
            update[1]+=(xd-yd).square().sum().item()
    return dict(rows=n,local_logit_relative=(stats['delta_logit2']/stats['full_logit2'])**.5,
                local_head_relative=(stats['delta_head2']/stats['full_head2'])**.5,
                per_response_param_relative=(stats['delta_response2']/stats['full_response2'])**.5,
                batch_param_relative=(norm[2]/norm[0])**.5,adamw_relative=(update[1]/update[0])**.5,
                dense_norm=norm[0]**.5,mass_norm=norm[1]**.5,paired_stats=stats)


def main(arm,steps=50):
    folder=ROOT/arm
    folder.mkdir(exist_ok=True,parents=True)
    train,_=data()
    torch.manual_seed(42); torch.set_num_threads(2)
    net=model(STUDENT,0); teacher=model(TEACHER,1).requires_grad_(False)
    assert all(getattr(net.config,k,0.)==0. for k in ('attention_dropout','resid_pdrop','embd_pdrop'))
    net.train()
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    pt,qt=[AutoTokenizer.from_pretrained(p) for p in (STUDENT,TEACHER)]
    objective=Objective(pt,qt,teacher.lm_head,'cuda:0')
    opt=Adam(net); acc=Accumulator(net)
    for step in range(steps):
        start=time.monotonic()
        if step==0:
            while not (QUEUE/'first.out.json').exists():time.sleep(1)
            batch=design.read(QUEUE/'first.out.json')
        else:
            meta=weights(net,arm,step); token=design.read(Path(meta))['sha256']
            batch=request(f'{arm}-{step}-{token[:16]}',arm,step,'train',meta)
        stage=train[step*64:(step+1)*64]
        assert hash_ids([template(pt,r['prompt']) for r in stage])==batch['prompt_hash']
        for g in acc.full:g.zero_()
        check=step==0 and arm=='BPM'
        acc.measuring=check
        if check:
            acc.delta=[torch.zeros_like(p,device='cpu',dtype=torch.float32) for p in net.parameters()]
        stats=dict(full_logit2=0.,delta_logit2=0.,full_head2=0.,delta_head2=0.,full_response2=0.,delta_response2=0.)
        routing=torch.zeros(6,device='cuda:0')
        count=0; total=0.; skipped=0; strict_count=0
        for i,(r,trajectory) in enumerate(zip(stage,batch['rows'],strict=True)):
            assert r['extra_info']['index']==trajectory['id']
            reply=trajectory['ids']
            example=prepared(objective,net,teacher,pt,qt,r['prompt'],reply)
            if example is None:
                skipped+=1;continue
            z,hs,h,tids,strict=example
            g,loss,n=local(objective,arm,z,reply,tids,h,strict)
            if arm=='Mass' and objective.args.stats:routing+=torch.stack(objective.args.stats).sum(0)
            strict_count+=len(strict)
            if check:
                m,_,n2=local(objective,'Mass',z,reply,tids,h,strict)
                assert n==n2
                if objective.args.stats:routing+=torch.stack(objective.args.stats).sum(0)
                d=g-m
                outside=torch.ones(len(g),dtype=torch.bool,device=g.device)
                outside[list(strict)]=False
                assert d[outside].abs().max().item()<1e-6 if outside.any() else True
                gs=g.square().sum(1); ds=d.square().sum(1); hh=hs.float().square().sum(1)
                for k,v in zip(('full_logit2','delta_logit2','full_head2','delta_head2'),(gs,ds,gs*hh,ds*hh)):
                    stats[k]+=v.double().sum().item()
                acc.mode='delta';acc.response_norm=0
                z.backward(d,retain_graph=True)
                stats['delta_response2']+=float(acc.response_norm)
            acc.mode='full';acc.response_norm=0
            z.backward(g)
            if check:stats['full_response2']+=float(acc.response_norm)
            count+=n;total+=loss
            del example,z,hs,h,g
            if (i+1)%16==0:print(arm,step+1,'backward',i+1,flush=True)
        if count==0:raise RuntimeError('No training rows')
        if check:
            result=diagnostic(acc,stats,count,net)
            save(folder/'paired.json',result)
            acc.delta=None;gc.collect()
        norm=opt.step(step+1,count,acc.full)
        report=dict(arm=arm,step=step+1,loss=total/count,grad_norm=norm,trained_rows=count,
                    strict_rows=strict_count,skipped_responses=skipped,rollout_key=batch['key'],
                    generated_tokens=sum(r['length'] for r in batch['rows']),routing=routing.tolist(),
                    seconds=time.monotonic()-start)
        save(folder/f'step-{step+1:02d}.json',report)
        print(report,flush=True)
    meta=weights(net,arm,steps)
    archive(net,arm)
    token=design.read(Path(meta))['sha256']
    out=request(f'{arm}-eval-{token[:16]}',arm,steps,'eval',meta)
    save(folder/'evaluation.json',out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=['BPM','Mass','Strict'])
    main(p.parse_args().arm)
