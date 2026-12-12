"""R1 frozen replay with post-update model and Adam tensors from original snapshots."""
import fcntl
import hashlib
import tempfile
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
OPT = HERE.parent
sys.path.insert(0, str(OPT/'nvlink_qwen3_20261211_7168/optimizer-diagnostics/direction-replay'))
import factorial_replay as factorial
sys.path.insert(0,str(OPT/'fusion'))
from experiment import BASE, ROOT, inputs, net, objective, logp, dump
from archive_io import get

@torch.no_grad()
def load_state(model,step,cache):
    path=ROOT/'formal/snapshots'/str(step)
    states={}
    spans={}
    params=dict(model.named_parameters())
    with safe_open(str(BASE/'model.safetensors'),framework='pt') as base:
        for rank in range(4):
            meta=json.loads((path/f'{rank}.json').read_text())
            assert meta['rank']==rank and meta['step']==step
            group={k:meta[k] for k in ('betas','lr','eps','wd')}
            if rank: assert group==previous
            previous=group
            with (path/f'{rank}.bin').open('rb') as f:
                for ent in meta['entries']:
                    name,start,n=ent['name'],ent['start'],ent['n']
                    assert f.tell()==ent['offset'] and list(params[name].shape)==ent['shape']
                    spans.setdefault(name,[]).append((start,n))
                    def storage(field):
                        path=cache/f"{rank}-{name}-{field}.bin"
                        return torch.from_file(str(path),shared=True,size=n,dtype=torch.float32)
                    m=storage("m")
                    v=storage("v")
                    states.setdefault(name,[]).append((start,{'exp_avg':m,'exp_avg_sq':v},0,n))
                    hashes=[hashlib.sha256() for _ in range(3)]
                    for j in range(0,n,1<<20):
                        k=min(n-j,1<<20)
                        z,_,_,mb,vb=[get(f) for _ in range(5)]
                        original=base.get_tensor(name).flatten()[start+j:start+j+k].float().numpy().view(np.uint32)
                        arrays=[original^z,mb,vb]
                        for h,a in zip(hashes,arrays):h.update(a)
                        dest=params[name].view(-1)[start+j:start+j+k]
                        for out,arr in zip((dest,m[j:j+k],v[j:j+k]),arrays):
                            out.copy_(torch.from_numpy(arr.view(np.float32)))
                    assert [h.hexdigest() for h in hashes]==[ent['sha'][i] for i in (0,3,4)]
                assert not f.read(1)
    assert set(params)==set(states)
    for name in states:
        end=0
        for start,n in sorted(spans[name]):
            assert start==end
            end+=n
        assert end==params[name].numel()
        states[name]=[x[1:] for x in sorted(states[name],key=lambda x:x[0])]
    group['weight_decay']=group.pop('wd')
    return group,states

def run(step,cache):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    rows=inputs()
    ids=[str(r['qid']) for r in rows]
    folds=[f['source'] for f in json.loads((OPT/'block_transfer/step25-fixed.json').read_text())['folds']]
    assert len(folds)==2 and all(len(f)==16 for f in folds) and sorted(sum(folds,[]))==sorted(ids)
    groups=[[ids.index(q) for q in fold] for fold in folds]
    model=net(BASE)
    teacher=net(BASE.parent/'teacher')
    frozen=[]
    with torch.no_grad():
        for r in rows:
            ref,ix=logp(model,r).double().topk(16)
            adv=ref.softmax(-1)*(logp(teacher,r).double().gather(1,ix)-ref)
            frozen.append((ref,ix,adv))
    del teacher
    if step:
        config,states=load_state(model,step,cache)
    else:
        config=dict(betas=[.9,.999],lr=1e-6,eps=1e-8,weight_decay=.01)
        states={}
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    params=list(model.named_parameters())
    initial=[p.detach().clone() for n,p in params]
    def score(i):
        ref,ix,adv=frozen[i]
        return objective(logp(model,rows[i]).gather(1,ix).double()-ref,adv).sum()
    with torch.no_grad():
        baseline=[score(i).item() for i in range(len(rows))]
    grads=[]; norms=[]
    for indices in groups:
        nt=sum(len(rows[i]['answer']) for i in indices)
        for i in indices: (-score(i)/nt).backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        assert norm.item()>0
        norms.append(norm.item())
        grads.append([p.grad.detach().cpu() for _,p in params])
        model.zero_grad(set_to_none=True)
    outputs=[]
    for f,indices in enumerate(groups):
        held=groups[1-f]
        measurements=[dict(question=ids[i],tokens=len(rows[i]['answer'])) for i in held]
        diagnostics={}
        for arm in factorial.METHODS:
            diagnostics[arm]=factorial.apply(params,initial,grads[f],grads[1-f],config,states,step,arm)
            with torch.no_grad():
                for i,row in zip(held,measurements): row[arm]=score(i).item()-baseline[i]
                for (_,p),before in zip(params,initial):p.copy_(before)
            print(step,f,arm,flush=True)
        if step==0:
            for a,b in [('sgd','momentum'),('precond_grad','adam')]:
                assert max(abs(r[a]-r[b])/r['tokens'] for r in measurements)<=2e-5
        outputs.append(dict(source_questions=folds[f],source_grad_norm=norms[f],rows=measurements,diagnostics=diagnostics))
    dump(HERE/f'step{step}.json',dict(step=step,folds=outputs,summary=factorial.aggregate(outputs),config=config))
if __name__=='__main__':
    step=int(sys.argv[1])
    with open(f'/tmp/r1-factorial-{step}.lock','a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        if not (HERE/f'step{step}.json').exists():
            with tempfile.TemporaryDirectory(prefix=f'r1-replay-{step}-',dir='/mnt/data5/ForkAudit') as temp:
                run(step,Path(temp))
