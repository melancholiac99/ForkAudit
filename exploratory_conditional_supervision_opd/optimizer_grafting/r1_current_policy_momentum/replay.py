"""Replay both directions from one physical post-update OPD checkpoint."""
import hashlib
import math
import sys
import torch
from transformers import AutoModelForCausalLM
from safetensors import safe_open
from common import BASE, HERE, TRAIN, WORK, json, save

step=int(sys.argv[1])
torch.set_num_threads(2)
torch.set_float32_matmul_precision('highest')
cfg=json.loads((TRAIN/'config.json').read_text())
alpha=cfg['alpha']
assert alpha==0.03580536326799765 and step in (10,25)
folder=TRAIN/f'checkpoints/global_step_{step}/actor'
def shards(field):
    return [torch.load(folder/f'{field}_world_size_4_rank_{r}.pt',map_location='cpu',mmap=True,weights_only=False) for r in range(4)]
weights=shards('model'); opt=shards('optim')
group,=opt[0]['param_groups']
assert all(s['param_groups']==[group] for s in opt)
beta=group['betas'][0]
assert beta==.9 and group['weight_decay']==.01 and group['lr']==1e-6
model=AutoModelForCausalLM.from_pretrained(BASE/'student',dtype=torch.float32,attn_implementation='sdpa').cuda().eval()
params=dict(model.named_parameters())
assert all(set(w)==set(params) for w in weights)
def before(name):
    blocks=[w[name] for w in weights]
    assert all(v.dtype==torch.float32 and len(v.placements)==1 and v.placements[0].dim==0 for v in blocks)
    return torch.cat([v.to_local().cuda() for v in blocks],dim=0).view_as(params[name])
def restore():
    with torch.no_grad():
        for name,p in params.items():p.copy_(before(name))
def locate_moments():
    # Native FSDP root flat parameter, followed by one flat per decoder layer.
    buckets=[[n for n in params if not n.startswith('model.layers.')]]
    buckets.extend([[n for n in params if n.startswith(f'model.layers.{i}.')] for i in range(model.config.num_hidden_layers)])
    pieces={}; audit=[[] for _ in range(4)]
    for pid,names in zip(group['params'],buckets,strict=True):
        width=(sum(params[n].numel() for n in names)+3)//4
        for s in opt:
            m=s['state'][pid]
            assert set(m)=={'step','exp_avg'} and int(m['step'])==step and m['exp_avg'].dtype==torch.float32 and m['exp_avg'].shape==(width,)
        pos=0
        for n in names:
            end=pos+params[n].numel()
            pieces[n]=[]
            for rank,s in enumerate(opt):
                lo=max(pos,rank*width); hi=min(end,(rank+1)*width)
                if lo<hi:
                    pieces[n].append(s['state'][pid]['exp_avg'][lo-rank*width:hi-rank*width])
                    audit[rank].append((n,lo-pos,hi-lo))
            pos=end
    # The original R1 FSDP instrumentation records name, rank and offsets. Only
    # the layout metadata is read here; all moment values come from formal50.
    for rank in range(4):
        meta=json.loads((BASE.__class__('/mnt/data4/ForkAudit/graft-A/formal/snapshots/10')/f'{rank}.json').read_text())
        assert audit[rank]==[(e['name'],e['start'],e['n']) for e in meta['entries']]
    return pieces
pieces=locate_moments()
def history(n):
    return torch.cat([x.cuda() for x in pieces[n]]).view_as(params[n])
restore()
with safe_open(str(WORK/f'export/{step}/model.safetensors'),framework='pt') as exported:
    for n,p in params.items():
        assert torch.equal(p.detach().to(torch.bfloat16).cpu(),exported.get_tensor(n))
rows=json.loads((WORK/f'rollouts-{step}.json').read_text())
bank=json.loads((WORK/'panel.json').read_text())
assert len(rows)==128 and [{k:r[k] for k in bank[0]} for r in rows]==bank
teacher=AutoModelForCausalLM.from_pretrained(BASE/'teacher',dtype=torch.float32,attn_implementation='sdpa').cuda().eval()
def hidden(net,row):
    seq=torch.tensor([row['prompt']+row['answer']],device='cuda')
    return net.model(seq,use_cache=False).last_hidden_state[0,len(row['prompt'])-1:-1]
def lp(net,h):
    return net.lm_head(h).log_softmax(-1)
frozen=[];grads=[];norms=[]
model.train()
assert not any(isinstance(x,torch.nn.Dropout) and x.p for x in model.modules())
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
for f in (0,1):
    batch=rows[f*64:(f+1)*64]
    nt=sum(len(r['answer']) for r in batch)
    for j,r in enumerate(batch):
        h=hidden(model,r)
        leaf=h.detach().requires_grad_()
        with torch.no_grad(): t=hidden(teacher,r)
        cached=[]
        for off in range(0,len(h),48):
            sl=slice(off,off+48)
            scores=lp(model,leaf[sl])
            with torch.no_grad():
                ref,ix=scores.topk(16)
                teach=lp(teacher,t[sl]).gather(1,ix)
                adv=ref.double().softmax(-1)*(teach.double()-ref.double())
                cached.append((ref.cpu(),ix.cpu(),adv.cpu()))
            # At the original weights the clipped ratio equals one, with
            # derivative one. Positive advantage increases log probability.
            (-(scores.gather(1,ix).double()*adv).sum()/nt).backward()
        h.backward(leaf.grad)
        frozen.append(cached)
        if (j+1)%16==0:print('gradient',step,f,j+1,flush=True)
    grad={n:p.grad.detach().cpu() for n,p in params.items()}
    grads.append(grad)
    norms.append(math.sqrt(sum(x.cuda().norm(dtype=torch.float64).item()**2 for x in grad.values())))
    model.zero_grad(set_to_none=True)
del teacher
model.eval()
model.gradient_checkpointing_disable()
torch.save(frozen,WORK/f'frozen-{step}.pt')

def dot(a,b):
    return sum(torch.dot(i.double(),j.double()).item() for i,j in zip(a.reshape(-1).split(1<<20),b.reshape(-1).split(1<<20),strict=True))
def scores(indices):
    result=[]
    for i in indices:
        h=hidden(model,rows[i]); total=0.
        for block,(p,ix,adv) in zip(h.split(48),frozen[i],strict=True):
            shift=lp(model,block).gather(1,ix.cuda()).double()-p.cuda().double()
            a=adv.cuda()
            ratio=shift.clamp(-20,20).exp()
            obj=torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a)
            total+=(torch.where(a<0,torch.maximum(3*a,obj),obj)-a).sum().item()
        result.append(total)
    return result

folds=[]
with torch.no_grad():
    for f in (0,1):
        held=list(range((1-f)*64,(2-f)*64))
        clip=min(1.,1/(norms[f]+1e-6))
        def vectors(n):
            g=grads[f][n].cuda().mul_(clip) if grads[f][n].device.type=='cpu' else grads[f][n]*clip
            old=history(n)
            return g,old,old.lerp(g,1-beta)
        ss={k:0. for k in ('gg','mm','oo','og','hg','hm')}
        for n in params:
            g,old,m=vectors(n); h=grads[1-f][n].cuda()
            for k,a,b in [('gg',g,g),('mm',m,m),('oo',old,old),('og',old,g),('hg',h,g),('hm',h,m)]:
                ss[k]+=dot(a,b)
        gn,mn,on=[math.sqrt(ss[k]) for k in ['gg','mm','oo']]
        hn=norms[1-f]; scale=alpha/(1-beta**(step+1)); r=scale*mn
        if min(gn,mn,hn)==0:
            folds.append(dict(source='AB'[f],undefined=True,norms=[gn,mn,hn]));continue
        projection=ss['hm']/mn-ss['hg']/gn
        diag=dict(source='AB'[f],clip=clip,source_grad_norm=norms[f],held_grad_norm=hn,r=r,T=r*projection,
                  normalized_T=projection/hn,old_cos=ss['og']/(on*gn) if on else None)
        baseline=scores(held)
        save(WORK/f'first-order-{step}-{f}.json',diag)
        arms={}
        for arm in ('M','G'):
            actual2=adaptive2=0.
            for n,p in params.items():
                orig=before(n);g,old,m=vectors(n)
                direction=m if arm=='M' else g
                coefficient=scale if arm=='M' else r/gn
                adaptive2+=coefficient**2*dot(direction,direction)
                p.copy_(orig).mul_(1-group['lr']*group['weight_decay']).add_(direction,alpha=-coefficient)
                if arm=='M':
                    # Exact native kernel ordering and chunk size from momentum_step.py.
                    for a,b,c,e in zip(orig.reshape(-1).split(1<<20),old.reshape(-1).split(1<<20),
                                       g.reshape(-1).split(1<<20),p.reshape(-1).split(1<<20),strict=True):
                        native=a.mul(1-group['lr']*group['weight_decay']).add_(b.lerp(c,1-beta),alpha=-scale)
                        assert torch.equal(native,e),n
                actual2+=sum((a.double()-b.double()).square().sum().item() for a,b in zip(p.reshape(-1).split(1<<20),orig.reshape(-1).split(1<<20),strict=True))
            got=scores(held)
            arms[arm]=[a-b for a,b in zip(got,baseline)]
            diag[arm+'_actual_move']=math.sqrt(actual2)
            diag[arm+'_adaptive_move']=math.sqrt(adaptive2)
            assert math.isclose(math.sqrt(adaptive2),r,rel_tol=1e-7)
            restore()
            print('scored',step,f,arm,flush=True)
        diag['rows']=[dict(qid=rows[i]['qid'],tokens=len(rows[i]['answer']),M=arms['M'][j],G=arms['G'][j]) for j,i in enumerate(held)]
        folds.append(diag)
save(HERE/f'step{step}.json',dict(step=step,alpha=alpha,beta=beta,weight_decay=group['weight_decay'],decay_lr=group['lr'],folds=folds,
     samples=[dict(qid=row['qid'],tokens=len(row['answer']),finish=row['finish'],answer_sha256=hashlib.sha256(str(row['answer']).encode()).hexdigest()) for row in rows]))
