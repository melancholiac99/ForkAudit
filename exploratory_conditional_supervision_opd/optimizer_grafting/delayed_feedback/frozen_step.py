"""Single-device FP32 fork of the verified graft step, with prompt-disjoint selection."""
import json
import sys
import time

import numpy as np
import torch
from sample import BASE, CACHE, HERE, dump, load_net, snapshots
from measure import objective
from selection import fit, value
from feedback_geometry import transfer

sys.path.insert(0,str(HERE.parents[1]/'residual_recovery/shared_direction'))
from packets import prepare
sys.path.insert(0,str(HERE.parents[1]/'directional_budget'))
from common import load_panel, scores

ARMS=('graft','fixed','temporal','intra','oracle')
def rows(label):
    return [r for i in range(0,64 if label=='B' else 32,8)
            for r in json.loads((CACHE/f'{label}-{i}.json').read_text())]

def reset(model,post):
    with torch.no_grad():
        for n,p in model.named_parameters(): p.copy_(post.get_parameter(n))

def hidden(model,r):
    ids=torch.tensor(r['prompt']+r['answer'][:-1],device='cuda')[None]
    return model.model(ids,use_cache=False).last_hidden_state[0,len(r['prompt'])-1:]

def features(model,teacher,allrows):
    with torch.inference_mode():
        for i,r in enumerate(allrows):
            path=CACHE/f'features-{i}.pt'
            if path.exists():continue
            s,t=hidden(model,r),hidden(teacher,r)
            parts=[]
            for x,y in zip(s.split(64),t.split(64)):
                p,idx=model.lm_head(x).log_softmax(-1).topk(16)
                q=teacher.lm_head(y).log_softmax(-1).gather(1,idx)
                parts.append((p.cpu(),idx.cpu(),(p.double().softmax(1)*(q-p).double()).cpu()))
            tmp=path.with_suffix('.tmp')
            torch.save(tuple(torch.cat(v) for v in zip(*parts)),tmp)
            tmp.replace(path)

def gradient(model,allrows,ix,label):
    folder=CACHE/label
    folder.mkdir(exist_ok=True)
    if (folder/'done.json').exists():return
    model.zero_grad(set_to_none=True)
    npos=sum(len(allrows[i]['answer']) for i in ix)
    for i in ix:
        _,idx,adv=torch.load(CACHE/f'features-{i}.pt')
        h=hidden(model,allrows[i])
        leaf=h.detach().requires_grad_()
        for start in range(0,len(h),64):
            sl=slice(start,start+64)
            lp=model.lm_head(leaf[sl]).log_softmax(-1).gather(1,idx[sl].cuda())
            denom=len(ix)*len(h) if label in ('O','T') else npos
            (lp.double()*adv[sl].cuda()).sum().div(denom).backward()
        h.backward(leaf.grad)
    for n,p in model.named_parameters():
        torch.save(p.grad.cpu(),folder/f'{n}.pt')
        p.grad=None
    dump(folder/'done.json',{'positions':npos,'indices':list(ix)})

def dot(x,y):
    return sum(torch.dot(a.double(),b.double()).item() for a,b in zip(x.flatten().split(1<<20),y.flatten().split(1<<20)))
def length(x):return x.norm(dtype=torch.float64).item()

def directions(m,v,step,meta):
    b1,b2=meta['betas']
    a=(m/(1-b1**step))/(v.sqrt()/(1-b2**step)**.5+meta['eps'])
    l=length(a)
    if l==0:return torch.zeros_like(m),a,0.
    return -m/length(m),-a/l,meta['lr']*l

def statistics(h,d):
    g,a,r=d
    return [r*dot(h,g),r*dot(h,a),dot(g,a),r*length(h)]

def read_grad(label,n):
    return torch.load(CACHE/label/f'{n}.pt',map_location='cuda')
def analyze(model,ss,allrows):
    from snapshot import ROOT
    meta=json.loads((ROOT/'formal/snapshots/25/0.json').read_text())
    b1,b2=meta['betas']
    ns=list(dict(model.named_parameters()))
    sizes=[sum(len(r['answer']) for r in allrows[i:i+32]) for i in (0,32)]
    wx=sizes[0]/sum(sizes)
    energies=np.zeros(4)
    for n in ns:
        x,y,b=(read_grad(k,n) for k in ('X','Y','B'))
        energies+=np.square([length(x),length(y),length(b),length(wx*x+(1-wx)*y-b)])
    norms=np.sqrt(energies)
    assert norms[3]/norms[2]<1e-4, norms
    clip=np.minimum(1.,1./(norms[:3]+1e-6))
    stats={k:[] for k in ('temporal','X','Y','oracle','eval')}
    timing={}
    geometry=[]
    for n in ns:
        m,v=[s.get_parameter(n).cuda() for s in ss[3:]]
        raw=[read_grad(k,n) for k in ('X','Y','B')]
        def next_dir(i):
            g=raw[i]*(-clip[i])
            return directions(m.lerp(g,1-b1),v.mul(b2).addcmul_(g,g,value=1-b2),26,meta)
        start=time.perf_counter()
        stats['temporal'].append(statistics(raw[2],directions(m,v,25,meta)))
        timing['temporal']=timing.get('temporal',0)+time.perf_counter()-start
        start=time.perf_counter()
        stats['X'].append(statistics(raw[1],next_dir(0)))
        stats['Y'].append(statistics(raw[0],next_dir(1)))
        timing['intra']=timing.get('intra',0)+time.perf_counter()-start
        d=next_dir(2)
        geometry.append({label:transfer(make(),d) for label,make in (
            ('previous',lambda:directions(m,v,25,meta)),('X',lambda:next_dir(0)),('Y',lambda:next_dir(1)))})
        stats['oracle'].append(statistics(read_grad('O',n),d))
        stats['eval'].append(statistics(read_grad('T',n),d))
    temporal,gt,_=fit(stats['temporal'])
    oracle,_,_=fit(stats['oracle'])
    grid=np.linspace(0.,1.,4097)
    curves=sum(value(a[:,0,None],a[:,1,None],a[:,2,None].clip(0,1),grid)
               for a in map(np.asarray,(stats['X'],stats['Y'])))/2
    intra=grid[curves.argmax(1)]
    gi=grid[curves.sum(0).argmax()]
    alphas=dict(graft=np.zeros(len(ns)),fixed=np.full(len(ns),.25),temporal=temporal,intra=intra,oracle=oracle)
    a,b,c,_=np.array(stats['eval']).T
    diagnostics={k:float((value(a,b,c.clip(0,1),alphas[k])-value(a,b,c.clip(0,1),g)).sum())
                 for k,g in [('temporal',gt),('intra',gi)]}
    dump(HERE/'selection.json',dict(blocks=ns,stats=stats,alpha={k:z.tolist() for k,z in alphas.items()},
         direction_transfer=geometry,valid_tokens=sizes,clip_factors=clip.tolist(),shared=[gt,gi],extra_held_projection=diagnostics,gradient_norms=norms.tolist(),component_seconds=timing))
    return alphas,clip[2],meta

@torch.inference_mode()
def evaluate(model,allrows,packets,state):
    gains=[]
    for i in range(80,96):
        p,idx,a=torch.load(CACHE/f'features-{i}.pt')
        h=hidden(model,allrows[i])
        logp=model.lm_head(h).log_softmax(-1).gather(1,idx.cuda()).cpu()
        gains.append((objective((logp-p).double(),a)-a).sum(1).mean().item())
    out=np.full((len(state),16),np.nan,np.float32)
    for kind,ix,tokens,rr,ids,_ in packets:
        if kind!='pairs':continue
        h=model.model(torch.tensor([tokens],device='cuda'),use_cache=False).last_hidden_state[0,rr]
        out[ix]=torch.cat([(model.lm_head.weight[j.long()]*v[:,None]).sum(-1)
                       for j,v in zip(torch.as_tensor(ids,device='cuda').split(32),h.split(32))]).cpu().numpy()
    assert np.isfinite(out).all()
    return gains,out

def run():
    torch.set_float32_matmul_precision('highest')
    allrows=rows('B')+rows('cal')
    ss=snapshots(25,'cuda')
    model=load_net(BASE,'cuda')
    reset(model,ss[0])
    teacher=load_net(BASE.parent/'teacher','cuda')
    features(model,teacher,allrows)
    del teacher
    assert model.config.attention_dropout==0
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    for label,ix in [('X',range(32)),('Y',range(32,64)),('B',range(64)),('O',range(64,80)),('T',range(80,96))]:
        start=time.perf_counter()
        gradient(model,allrows,ix,label)
        print('gradient',label,time.perf_counter()-start,flush=True)
    model.gradient_checkpointing_disable()
    model.eval()
    alphas,clip,meta=analyze(model,ss,allrows)
    packets,state=prepare()
    old,teacher,idx,near,dyad=load_panel(state)
    _,initial=evaluate(model,allrows,packets,state)
    baseline=scores(old,teacher,initial-old,idx)['contrast']
    b1,b2=meta['betas']
    results={}
    arrays={'initial':initial,'state':state}
    with torch.no_grad():
        for k in ARMS:
            sq=0
            for (n,p),alpha in zip(model.named_parameters(),alphas[k]):
                prior=ss[0].get_parameter(n).cuda()
                m,v=[s.get_parameter(n).cuda() for s in ss[3:]]
                g=read_grad('B',n)*(-clip)
                dg,da,r=directions(m.lerp(g,1-b1),v.mul(b2).addcmul_(g,g,value=1-b2),26,meta)
                p.copy_(prior*(1-meta['lr']*meta['wd']))
                if r:
                    mix=dg*(1-alpha)+da*alpha
                    p.add_(mix,alpha=r/length(mix))
                sq+=length(p-prior)**2
            gains,z=evaluate(model,allrows,packets,state)
            arrays[k]=z
            behavior=scores(old,teacher,z-old,idx)['contrast']-baseline
            results[k]=dict(finite=gains,actual_norm=sq**.5,contrast=behavior.mean(),near=behavior[near].mean())
            print('arm',k,flush=True)
    np.savez_compressed(HERE/'panel.npz',**arrays)
    dump(HERE/'receipts.json',dict(arms=results,qids=[r['qid'] for r in allrows],peak_cuda_bytes=torch.cuda.max_memory_allocated()))

if __name__=='__main__':run()
