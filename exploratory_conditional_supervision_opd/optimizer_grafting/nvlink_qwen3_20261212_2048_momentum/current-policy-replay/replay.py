"""Cross-question Qwen3 replay. One fresh single-GPU process per held-out fold."""
import os,sys,json,math,gzip,hashlib
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from preflight_replay import load_model,objective,restore
import native_momentum as native
k,src=map(int,sys.argv[1:])
assert k in (10,25) and src in (1,2)
dst=3-src
source,held='AB'[src-1],'AB'[dst-1]
cap=Path(f'capture-{k}')
out=Path(f'{k}-{source}to{held}')
out.mkdir(exist_ok=True)
def save(name,d):
    (out/name).write_text(json.dumps(d,allow_nan=False,indent=1)+'\n')
def read(p):return torch.load(p,map_location='cpu',weights_only=False,mmap=True)
torch.set_float32_matmul_precision('highest')
panel=read(cap/f'panel-{dst}.pt')
picks={tuple(x['prompt']):x for x in json.loads(Path('pool.json').read_text())['picks'] if x['fold']==held}
examples=[]
with gzip.open(out/'responses.jsonl.gz','wt') as f:
    for j in range(64):
        ids=panel['input_ids'][j]
        mask=panel['attention_mask'][j].bool()
        q=tuple(ids[:-2048][mask[:-2048]].tolist())
        item=picks.pop(q)
        valid=mask[-2048:]
        if 'response_mask' in panel:assert torch.equal(valid,panel['response_mask'][j].bool())
        n=int(valid.sum())
        assert n and valid[:n].all() and torch.equal(ids[-2048:],panel['responses'][j])
        row=dict(index=item['index'],question=item['question'],tokens=n,held=held,step=k)
        f.write(json.dumps(dict(row,response=ids[-2048:][:n].tolist()))+'\n')
        support,old,teacher,adv=(panel[name][j,:n] for name in ['student_top_k_ids','student_top_k_log_probs','teacher_on_student_log_probs','advantages'])
        assert all(t.shape==(n,16) and torch.isfinite(t).all() for t in (support,old,teacher,adv))
        examples.append((row,ids[mask].long()[None].cuda(),support.long().cuda(),adv.double().cuda()))
assert not picks
N=sum(x[0]['tokens'] for x in examples)
print('panel verified',held,N,flush=True)
net=load_model(f'../eval-step{k}/momentum-fp32','cuda',torch.float32)
params=list(net.named_parameters())
assert len(params)==310
initial=[p.detach().clone() for name,p in params]
def logp(seq,support):
    n=len(support)
    h=net.model(input_ids=seq,use_cache=False).last_hidden_state[0,-n-1:-1]
    # Single projection per answer, same full-vocabulary normalization as preflight.
    scores=torch.nn.functional.linear(h,net.get_output_embeddings().weight)
    return scores.gather(-1,support)-scores.logsumexp(-1,keepdim=True)
refs=[]
for i,(row,seq,support,a) in enumerate(examples):
    lp=logp(seq,support)
    ref=lp.detach().clone()
    refs.append(ref)
    loss=-objective((lp-ref).double(),a).sum()
    row['loss0_sum']=loss.item()
    (loss/N).backward()
    if i%16==15:print('h',i+1,flush=True)
torch.save([t.cpu() for t in refs],out/'ref.pt')
actor=Path(f'../momentum-50/checkpoints/global_step_{k}/actor')
opts=[read(actor/f'optim_world_size_4_rank_{rank}.pt') for rank in range(4)]
grads=[read(cap/f'grad-{src}-{rank}.pt') for rank in range(4)]
group,=opts[0]['param_groups']
beta=group['betas'][0];alpha=group[native.ALPHA_KEY]
assert all(o['param_groups']==[group] for o in opts)
assert alpha==json.loads(Path(f'verified-{k}.json').read_text())['alpha']
coef=alpha/(1-beta**(k+1))
decay=1-group['lr']*group['weight_decay']
layout=json.loads(Path('layout.json').read_text())
buffers={}
for j,(pid,entries) in enumerate(zip(group['params'],layout,strict=True)):
    parts=[o['state'][pid] for o in opts]
    assert all(int(st['step'])==k for st in parts)
    ms=[st['exp_avg'] for st in parts]
    gs=[g[j] for g in grads]
    assert all(m.shape==g.shape and m.dtype==g.dtype==torch.float32 for m,g in zip(ms,gs))
    m,g=[torch.cat([x.flatten().cuda() for x in pieces]) for pieces in (ms,gs)]
    offset=0
    for name,n in entries:
        buffers[name]=(m[offset:offset+n],g[offset:offset+n])
        offset+=n
    assert 0<=m.numel()-offset<4
assert set(buffers)==set(dict(params))
S=torch.zeros(7,dtype=torch.double,device='cuda')
state={}
with torch.no_grad():
    for name,p in params:
        m,g=buffers[name]
        for a,b,c in zip(m.split(1<<21),g.split(1<<21),p.grad.flatten().split(1<<21),strict=True):
            d=a.lerp(b,1-beta).double()
            a,b,c=a.double(),b.double(),c.double()
            S+=torch.stack([v.sum() for v in (a*a,b*b,c*c,d*d,a*b,c*d,c*b)])
        p.grad=g.view_as(p)
        state[p]=dict(step=k,exp_avg=m.view_as(p))
mm,gg,hh,dd,mg,hd,hg=S.tolist()
assert torch.isfinite(S).all() and gg<=1.0001
if min(dd,gg,hh)<=0:
    save('undefined.json',dict(status='undefined',sums=S.tolist()))
    sys.exit(0)
r=coef*math.sqrt(dd)
T=r*(hd/math.sqrt(dd)-hg/math.sqrt(gg))
record=dict(step=k,source=source,held=held,tokens=N,alpha=alpha,beta=beta,r=r,
    m_norm=math.sqrt(mm),g_norm=math.sqrt(gg),h_norm=math.sqrt(hh),
    cos_old_g=mg/math.sqrt(mm*gg) if mm else None,T=T,Tnorm=T/(r*math.sqrt(hh)),
    cos_M=hd/math.sqrt(hh*dd),cos_G=hg/math.sqrt(hh*gg))
save('prediction.json',record)
print(record,flush=True)
# Use the original update code on a consolidated model. No further sharding.
native.dist=NS(all_reduce=lambda tensor:None,get_rank=lambda:0)
native.layout=lambda module,ps: ([(name,p,NS(in_shard=True,offset_in_shard=0,numel_in_shard=p.numel()),p.numel()) for name,p in params],{'lm_head.weight':'model.embed_tokens.weight'})
os.environ['OPD_OPTIMIZER_RUN']=str(out)
opt=NS(state=state,param_groups=[dict(group,params=[p for _,p in params])])
actor=NS(actor_module=net,actor_optimizer=opt)
@torch.no_grad()
def apply_and_score(arm):
    if arm=='M':
        expected={p:state[p]["exp_avg"].lerp(p.grad,1-beta) for _,p in params}
        native.step(actor)
        assert all(state[p]["step"]==k+1 and torch.equal(state[p]["exp_avg"],expected[p]) for _,p in params)
        del expected
        c=coef
    else:
        restore(params,initial)
        c=r/math.sqrt(gg)
    total=torch.zeros(3,dtype=torch.double,device='cuda')
    for (name,p),base in zip(params,initial,strict=True):
        direction=state[p]['exp_avg'] if arm=='M' else buffers[name][1].view_as(p)
        if arm=='G':p.mul_(decay).add_(direction,alpha=-c)
        for w,v,u in zip(*(t.flatten().split(1<<21) for t in (p,base,direction)),strict=True):
            target=v.clone().mul_(decay).add_(u,alpha=-c)
            total[0]+=(u*c).double().square().sum()
            total[1]+=(w.double()-v.double()).square().sum()
            total[2]=torch.maximum(total[2],(w-target).abs().max())
    pre,actual,error=total.tolist()
    assert error==0 and math.isclose(math.sqrt(pre),r,rel_tol=1e-6)
    if arm=='M':assert math.isclose(math.sqrt(actual),actor.selfrl_move,rel_tol=1e-10)
    record[arm]=dict(pre_decay=math.sqrt(pre),actual=math.sqrt(actual),max_error=error)
    gain=0
    for (row,seq,support,a),ref in zip(examples,refs,strict=True):
        lp=logp(seq,support)
        loss=-objective((lp-ref).double(),a).sum().item()
        row['loss'+arm+'_sum']=loss
        row['gain'+arm+'_sum']=row['loss0_sum']-loss
        gain+=row['gain'+arm+'_sum']
    record['G_'+arm]=gain/N
    print(arm,record[arm],gain/N,flush=True)
apply_and_score('M')
apply_and_score('G')
record['delta']=record['G_M']-record['G_G']
save('per_question.json',[e[0] for e in examples])
save('result.json',record)
