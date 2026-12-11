"""FP32 frozen Top16 replay; optimize the positive clipped surrogate."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM
from panel import BASE, OUT, held, write, bank

train = json.loads((OUT/'train.json').read_text())
assert [dict(qid=x['qid'],prompt=x['prompt']) for x in train] == bank
groups = dict(A=train[:64], B=train[64:], H=held)
quarters = sys.argv[1:] == ['--quarters']
assert not sys.argv[1:] or quarters
if quarters:
    groups = {f'Q{i}':train[32*i:32*(i+1)] for i in range(4)}
    assert all(len(q)==32 for q in groups.values()) and (OUT/'panel.pt').is_file()
torch.backends.cuda.matmul.allow_tf32 = False
def load(path, device):
    return AutoModelForCausalLM.from_pretrained(BASE/path,torch_dtype=torch.float32,
                attn_implementation='sdpa').to(device).eval()

model = load('student','cuda:0')
teacher = load('teacher','cuda:1')
w = dict(model.named_parameters())
base = {k:p.detach().cpu() for k,p in w.items()}
def body(net,row):
    seq = torch.tensor([row['prompt']+row['answer']],device=net.device)
    return net.model(seq,use_cache=False).last_hidden_state[0,len(row['prompt'])-1:-1]

def gradient(key):
    path = OUT/f'{key}.pt'
    if path.exists():
        return
    rows = groups[key]
    n = sum(len(x['answer']) for x in rows)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    assert not any(isinstance(m,torch.nn.Dropout) and m.p for m in model.modules())
    model.zero_grad(set_to_none=True)
    cache = []
    for row in rows:
        h = body(model,row)
        leaf = h.detach().requires_grad_()
        with torch.no_grad():
            t = body(teacher,row)
        chunks = []
        for j in range(0,len(h),48):
            sl = slice(j,j+48)
            lp = model.lm_head(leaf[sl]).log_softmax(-1)
            p,ix = lp.topk(16)
            with torch.no_grad():
                tl = teacher.lm_head(t[sl]).log_softmax(-1).gather(1,ix.to(teacher.device)).to(p.device)
                a = p.detach().double().softmax(-1)*(tl-p).double()
            (a*p/n).sum().backward()
            if key=='H':
                chunks.append((p.detach().cpu(),ix.cpu(),a.cpu()))
        h.backward(leaf.grad)
        cache.append(chunks)
    if key=='H':
        torch.save(cache,OUT/'panel.pt')
    temp=path.with_suffix('.tmp')
    torch.save({k:p.grad.cpu() for k,p in w.items()},temp)
    temp.replace(path)
    model.zero_grad(set_to_none=True)

for group in groups:
    gradient(group)
del teacher
model.eval()
model.gradient_checkpointing_disable()
g = {k:torch.load(OUT/f'{k}.pt',mmap=True,map_location='cpu',weights_only=True) for k in groups}
n = {k:sum(len(x['answer']) for x in rows) for k,rows in groups.items()}
def source(group,k):
    if group in g:
        return g[group][k].cuda()
    return (g['A'][k].cuda()*(n['A']/(n['A']+n['B'])) +
            g['B'][k].cuda()*(n['B']/(n['A']+n['B'])))
panel = torch.load(OUT/'panel.pt',weights_only=True)
@torch.no_grad()
def scores():
    out = []
    for row,chunks in zip(held,panel,strict=True):
        h=body(model,row)
        total=0.
        for hs,(p,ix,a) in zip(h.split(48),chunks,strict=True):
            delta=model.lm_head(hs).log_softmax(-1).gather(1,ix.cuda())-p.cuda()
            ratio=delta.double().clamp(-20,20).exp()
            a=a.cuda()
            obj=torch.minimum(a*ratio,a*ratio.clamp(.8,1.2))
            total+=(torch.where(a<0,torch.maximum(3*a,obj),obj)-a).sum().item()
        out.append(total)
    return np.array(out)
all_rows={}
geom={}
with torch.no_grad():
    for group in (groups if quarters else ('A','B','C')):
        norm=math.sqrt(sum(source(group,k).norm(dtype=torch.float64).item()**2 for k in w))
        clip=min(1.,1/(norm+1e-6))
        geo=[]
        for arm in ('adam','graft'):
            move2=0.
            for k,p in w.items():
                x=source(group,k)*clip
                u=x/(x.abs()+1e-8)
                if arm=='graft':
                    u=x*(u.norm(dtype=torch.float64)/x.norm(dtype=torch.float64).clamp_min(1e-300)).to(x)
                    flat=x.flatten()
                    count=int(flat.count_nonzero())
                    if count and not quarters:
                        idx=flat.abs().topk(math.ceil(count/10),sorted=False).indices
                        ref=g['H'][k].cuda().flatten()
                        a,b=flat[idx],ref[idx]
                        geo.append(dict(block=k,count=len(idx),agree=int((a.sign()==b.sign()).sum()),
                                        heldout_top_dot=(u.flatten()[idx]*b).sum(dtype=torch.float64).item(),
                                        heldout_all_dot=(u.flatten()*ref).sum(dtype=torch.float64).item()))
                        if group in ('A','B'):
                            other=g['B' if group=='A' else 'A'][k].cuda().flatten()[idx]
                            geo[-1]['other_half_agree']=int((a.sign()==other.sign()).sum())
                old=base[k].cuda()
                p.copy_((old*(1-1e-6*.01)).add_(u,alpha=1e-6))
                move2+=(p-old).norm(dtype=torch.float64).item()**2
            label=f'{group}_{arm}'
            all_rows[label]=scores().tolist()
            geom[label]=dict(norm=norm,clip=clip,displacement=math.sqrt(move2))
            write('quarters_partial.json' if quarters else 'partial.json',dict(rows=all_rows,geometry=geom))
        if not quarters:
            write(f'{group}_blocks.json',geo)
        if group == 'B':
            from rank_transfer import run as rank_transfer
            rank_transfer(w,base,g,geom,all_rows,scores,np.array([len(r['answer']) for r in held]),
                          [r['qid'] for r in held],write)
length=np.array([len(x['answer']) for x in held])
if quarters:
    write('quarters.json',dict(qids=[r['qid'] for r in held],held_lengths=length.tolist(),
        tokens=n, rows=all_rows,geometry=geom))
    sys.exit(0)
d={k:np.array(all_rows[k+'_graft'])-all_rows[k+'_adam'] for k in 'ABC'}
draw=np.random.default_rng(7128).integers(32,size=(10000,32))
def stat(x):
    return [x.sum()/length.sum(),*np.percentile(x[draw].sum(1)/length[draw].sum(1),[2.5,97.5])]
half=(d['A']+d['B'])/2
assert all(np.isfinite(x).all() for x in all_rows.values())
write('results.json',dict(qids=[r['qid'] for r in held],tokens=n,held_lengths=length.tolist(),
    rows=all_rows,geometry=geom,batch64=stat(half),batch128=stat(d['C']),interaction=stat(d['C']-half)))
