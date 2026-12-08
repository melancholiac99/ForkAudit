"""Finite FP32 global-step replay. Keep large temporary directions only in VRAM."""
import argparse
import hashlib
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from common import EXP,HERE,SHARED,LAMBDAS,S0,trial,coeff,base_gram,geometry,load_panel
sys.path[:0]=[str(EXP/'optimizer_grafting'),str(EXP/'functional_only'),str(SHARED)]
from replay import lp,hidden,objective,engine,data,block
from packets import prepare,shards,hash_prompt
from functional import components

def questions(stage):
    if stage=='base':
        rows=data.load()
    else:
        path=Path('/tmp/s1-capture-A25/batch.pt')
        b=torch.load(path,map_location='cpu')
        expected=json.loads((EXP/'mechanism/aggregation/results.json').read_text())[stage]['batch']
        for k in ('input_ids','student_top_k_ids','response_mask','student_top_k_log_probs','teacher_on_student_log_probs'):
            assert hashlib.sha256(b[k].contiguous().numpy().tobytes()).hexdigest()==expected[k]
        coeffs=json.loads(Path("/mnt/data4/ForkAudit/directional-budget/coefficients.json").read_text())
        rows=[]
        for i,valid in enumerate(b['response_mask'].bool()):
            assert valid.all() and len(valid)==2048
            att=b['attention_mask'][i].bool();seq=b['input_ids'][i][att].long()
            slp=b['student_top_k_log_probs'][i,valid].float();tlp=b['teacher_on_student_log_probs'][i,valid].float()
            a=slp.softmax(-1)*(tlp-slp)
            rows.append(dict(q=i,prompt=hash_prompt(seq[:-2048].tolist()),tok=seq,
                pred=torch.arange(len(seq)-2049,len(seq)-1),ids=b['student_top_k_ids'][i,valid].long(),
                a=a,lp=slp,lq=tlp,coeff=coeffs[hashlib.sha256(b["input_ids"][i].numpy().tobytes()).hexdigest()]))
    hashes=[x['prompt'] for x in rows];assert len(set(hashes))==64
    for x in rows:
        x['fold']=int(x['prompt']>sorted(hashes)[31])
        m,e,_=components(x['lp'],x['a']);x.update(f=(m+e).float(),r=(x['a'].double()-e).float())
    return rows

@torch.no_grad()
def model_at(stage):
    model=engine.setup()
    if stage=='A25':
        root=data.VOL/'short-prefix-opd/baseline-2048/checkpoints/global_step_25/actor'
        src=[torch.load(root/f'model_world_size_4_rank_{i}.pt',weights_only=False,mmap=True,map_location='cpu') for i in range(4)]
        for n,p in model.named_parameters():
            v=[d[n] for d in src]
            assert all(t.placements[0].is_shard(dim=0) and t.dtype==torch.float32 for t in v)
            offset=0
            for t in v:
                a=t.to_local();p[offset:offset+len(a)].copy_(a);offset+=len(a)
            assert offset==len(p)
    return model

def gradients(stage,rows,model):
    dest={}
    labels=['A0','A1','F0','F1','R0','R1']
    for i,label in enumerate(labels):
        f=int(label[1]); storage='cuda:'+str(1+i//2)
        if stage=='base':
            if label[0]=='R':continue
            parts=shards(label)
            dest[label]={name:block(parts,name,p).to(storage) for name,p in model.named_parameters()}
        else:
            from native_a25 import shard
            parts={}
            for rank in range(4):
                for name,entry in torch.load(shard(label,rank),mmap=True,map_location='cpu').items():
                    parts.setdefault(name,[]).append(entry)
            dest[label]={name:block(parts,name,p).to(storage) for name,p in model.named_parameters()}
    g=base_gram() if stage=='base' else np.zeros((6,6))
    for i,a in enumerate(labels):
        if a not in dest:continue
        for j,b in enumerate(labels[:i+1]):
            if b not in dest:continue
            acc=torch.zeros((),device='cuda:0',dtype=torch.float64)
            for name,v in dest[a].items():
                for x,y in zip(v.flatten().split(1<<20),dest[b][name].flatten().split(1<<20)):
                    acc+=torch.dot(x.to('cuda:0',torch.float64),y.to('cuda:0',torch.float64))
            g[i,j]=g[j,i]=acc.item()
    ref=json.loads((EXP/f'functional_only/fr_gradient/{stage}.json').read_text())
    for i,a in enumerate('AFR'):
        ix=slice(2*i,2*i+2)
        assert abs(np.sqrt(g[ix,ix].sum())/ref['norms'][a]-1)<.035,(stage,a,g[ix,ix],ref['norms'][a])
    if stage=='base':
        np.testing.assert_allclose(g[:4,:4],json.loads((SHARED/'geometry.json').read_text())['gram'],rtol=1e-5)
    return dest,g

@torch.no_grad()
def apply(weights,dest,g,fold,l,scale):
    c=coeff(g,fold,l)*S0*scale
    par={};ss=torch.zeros(3,device='cuda',dtype=torch.float64)
    for n,p in weights.items():
        a=dest[f'A{fold}'][n].to(p.device)
        f=dest[f'F{fold}'][n].to(p.device)
        u=a.mul(c[fold]).add_(f,alpha=c[fold+2])
        par[n]=p+u
        for upd,old,src in zip(par[n].flatten().split(1<<20),p.flatten().split(1<<20),u.flatten().split(1<<20)):
            d=(upd-old).double();target=src.double()
            ss+=torch.stack((torch.dot(d,d),torch.dot(target,target),torch.dot(d,target)))
    x,y,z=ss.tolist();assert abs(np.sqrt(x)/(S0*scale)-1)<1e-3 and z/np.sqrt(x*y)>.9999
    return par,dict(norm=np.sqrt(x),intended_norm=np.sqrt(y),cosine=z/np.sqrt(x*y))

@torch.no_grad()
def panel(model,par,packets,state):
    out=np.full((len(state),16),np.nan,dtype=np.float32)
    for kind,ix,tok,rr,ids,_ in packets:
        if kind!='pairs':continue
        h=hidden(model,par,tok,rr)
        out[ix]=torch.cat([(par['lm_head.weight'][j.long()]*v[:,None]).sum(-1)
                  for j,v in zip(torch.as_tensor(ids,device='cuda').split(32),h.split(32))]).cpu().numpy()
    assert np.isfinite(out).all()
    return out

def folded_directions(fold, model):
    from native_a25 import shard
    dest = {}
    for label in (f'A{fold}', f'F{fold}'):
        parts = {}
        for rank in range(4):
            for name, entry in torch.load(shard(label,rank), mmap=True, map_location='cpu').items():
                parts.setdefault(name, []).append(entry)
        dest[label] = {name:block(parts,name,p) for name,p in model.named_parameters()}
    return dest

def run_fold(args):
    fold, multipliers = args
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','0,1,2,3').split(',')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=visible[fold])
    subprocess.run([sys.executable,__file__,'A25',str(fold),*map(str,multipliers)],env=env,check=True)

def main(stage, fold=None, extras=()):
    begin=time.monotonic()
    folder=HERE/stage;folder.mkdir(exist_ok=True)
    rows=questions(stage);model=model_at(stage);weights=dict(model.named_parameters())
    packets,state=prepare()
    hashes={x['prompt'] for x in rows}
    from forward import trajectories
    assert all(hash_prompt(p) not in hashes for _,_,_,p,_,_ in trajectories())
    if fold is None:
        dest,g=gradients(stage,rows,model)
        (folder/'geometry.json').write_text(json.dumps(geometry(g),indent=2)+'\n')
        if stage=='A25':
            del dest,weights,model
            torch.cuda.empty_cache()
            with ThreadPoolExecutor(2) as pool:
                list(pool.map(run_fold, [(0,()), (1,())]))
                from budget_results import analyze
                tests=analyze(stage)['tests']
                extra=[l for l in (1.25,2.) if tests[str(l)]['pass']]
                if extra:
                    list(pool.map(run_fold, [(0,extra),(1,extra)]))
            (folder/'timing.json').write_text(json.dumps(dict(seconds=time.monotonic()-begin,
                fold_peaks_bytes=[json.loads((folder/f'worker{f}.json').read_text()) for f in (0,1)]))+'\n')
            return
    else:
        g=np.array(json.loads((folder/'geometry.json').read_text())['gram'])
        dest=folded_directions(fold,model)
    with torch.no_grad():
        old=[lp(model,weights,x).cpu() for x in rows]
        old_z=panel(model,weights,packets,state)
        ref=load_panel(state)[0]
        if stage=='base':
            diff=old_z-ref
            assert np.abs(diff-diff.mean(1,keepdims=True)).max()<.01
        if fold in (None,0):
            tmp=folder/'baseline.partial.npz'
            np.savez_compressed(tmp,state=state,z=old_z)
            tmp.replace(folder/'baseline.npz')
        def one(f,l,s):
            name=trial(f,l,s);path=folder/(name+'.npz')
            if path.exists():return
            par,actual=apply(weights,dest,g,f,l,s)
            oq=[];ov=[]
            for x,b in zip(rows,old):
                if x['fold']==f:continue
                shift=(lp(model,par,x)-b.cuda()).double();vals=[]
                for k in ('a','f'):
                    a=x[k].cuda().double()
                    vals.append(float((objective(shift,a)-a).sum()*x['coeff']))
                oq.append(x['q']);ov.append(vals)
            z=panel(model,par,packets,state)
            tmp=folder/(name+'.partial.npz')
            np.savez_compressed(tmp,questions=oq,objective=ov,z=z,**actual)
            tmp.replace(path);print(stage,name,np.sum(ov,axis=0),flush=True)
        if fold is not None:
            if extras:
                for l in extras:
                    for s in (.5,2.):one(fold,l,s)
            else:
                for l in LAMBDAS:one(fold,l,1.)
                for s in (.5,2.):
                    for l in (1.,1.5):one(fold,l,s)
            (folder/f'worker{fold}.json').write_text(json.dumps(torch.cuda.max_memory_allocated())+'\n')
            return
        for f in (0,1):
            for l in LAMBDAS:one(f,l,1.)
            for s in (.5,2.):
                for l in (1.,1.5):one(f,l,s)
        from budget_results import analyze
        result=analyze(stage)
        for l in (1.25,2.):
            if result['tests'][str(l)]['pass']:
                for f in (0,1):
                    for s in (.5,2.):one(f,l,s)
    (folder/'timing.json').write_text(json.dumps(dict(seconds=time.monotonic()-begin,peak_cuda=[torch.cuda.max_memory_allocated(i) for i in range(4)]))+'\n')

if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else None,tuple(map(float,sys.argv[3:])))
