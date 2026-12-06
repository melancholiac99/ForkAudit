import gzip
import json
import sys
import time
from pathlib import Path
import torch

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from experiment import basis,cache,groups,ks,load_rows,seeds,save
from oracle import optimize as archived_solver
from run import ROOT
from safetensors import safe_open

def fetch_states(g,f):
    s,t,names=load_rows(g,f)
    rows=[r for r in json.loads((D.parent/'states.json').read_text())[g] if r['fold']==f]
    meta=[dict(i=r['i'],prompt=r['name'],index=j,position=r['pos'][j]) for r in rows for j in range(32)]
    assert names==[m['prompt'] for m in meta]
    return s,t,meta

def solver(s,t,b):
    lp=t.log_softmax(1)
    q=lp.exp()
    c=torch.zeros((len(s),len(b)),dtype=b.dtype,device=b.device)
    tar=q@b.T
    const=(q*(lp-s)).sum(1)
    def value(x):
        return (s+x@b).logsumexp(1)-(x*tar).sum(1)+const
    eye=torch.eye(len(b),device=b.device,dtype=b.dtype)
    counts=torch.zeros(len(s),device=b.device,dtype=torch.long)
    for it in range(101):
        p=(s+c@b).softmax(1)
        mu=p@b.T
        grad=mu-tar
        h=(b[None]*p[:,None,:])@b.T-mu[:,:,None]*mu[:,None,:]
        step=torch.linalg.solve(h+1e-12*eye,grad.unsqueeze(2)).squeeze(2)
        dec=(grad*step).sum(1)
        done=(grad.abs().amax(1)<1e-9)&(dec<1e-9)
        if done.all() or it==100: break
        counts+=~done
        step[done]=0
        alpha=torch.ones_like(dec)
        old=value(c)
        for _ in range(48):
            new=c-alpha[:,None]*step
            bad=value(new)>old-1e-4*alpha*dec+1e-13
            if not bad.any(): break
            alpha[bad]*=.5
        c=new
    return c,counts,done,grad.abs().amax(1),dec

def reproduce(g,f):
    old=json.loads((D.parent/f'oracle_{g}_{f}.json').read_text())
    s,t,names=load_rows(g,f)
    ids=[names.index(n)+16 for n in old['names']]
    s,t=s[ids],t[ids]
    err={}
    for key,v in old.items():
        if ':' not in key:continue
        n,k=key.split(':')
        b=basis(n,f)[:int(k)]
        fit=archived_solver(s,t,b)[1]
        c,_,ok,_,_=solver(s.double(),t.double(),b.double())
        assert ok.all()
        lp=t.double().log_softmax(1)
        z=(s.double()+c@b.double()).log_softmax(1)
        vals=(lp.exp()*(lp-z)).sum(1).tolist()
        err[key]=[max(abs(a-b) for a,b in zip(ary,v['optimized'])) for ary in (fit,vals)]
    assert max(max(v) for v in err.values())<1e-7
    save(D/f'reproduction_{g}_{f}.json',err)

def newbases():
    with safe_open(str(ROOT/'student/model.safetensors'),framework='pt',device='cpu') as h:
        w=h.get_tensor('lm_head.weight').cuda().float()
    for seed in seeds:
        for kind in ['Gaussian','Student']:
            gen=torch.Generator(device='cuda').manual_seed(seed)
            v=(torch.randn(w.shape[0],64,device='cuda',generator=gen) if kind=='Gaussian' else
               w@torch.randn(w.shape[1],64,device='cuda',generator=gen))
            b=torch.linalg.qr(v-v.mean(0)).Q.T.contiguous()
            torch.save(b.cpu(),cache/f'audit_{kind}_{seed}.pt')

def components(lp,lr,order,k):
    # Group log masses via logsumexp on each partition, including tiny tails.
    a=lp.gather(1,order)
    b=lr.gather(1,order)
    mass=0
    parts=[]
    for lo,hi in [(0,k),(k,a.shape[1])]:
        x,y=a[:,lo:hi],b[:,lo:hi]
        u,v=x.logsumexp(1),y.logsumexp(1)
        mass=mass+u.exp()*(u-v)
        parts.append((x.exp()*((x-u[:,None])-(y-v[:,None]))).sum(1))
    return torch.stack([mass,*parts],1)
def run(g,f):
    start=time.monotonic()
    s,t,meta=fetch_states(g,f)
    ids=[i for i,m in enumerate(meta) if m['index'] in (0,8,16,24,31)]
    s,t,meta=s[ids].double(),t[ids].double(),[meta[i] for i in ids]
    lp,ls=t.log_softmax(1),s.log_softmax(1)
    q,p=lp.exp(),ls.exp()
    order=t.argsort(dim=1,descending=True,stable=True)
    pids=s.argsort(dim=1,descending=True,stable=True)[:,:64]
    sortedq=q.gather(1,order)
    mass=sortedq.cumsum(1)
    for key,vec in dict(Hq=-(q*lp).sum(1),Hp=-(p*ls).sum(1),n95=(mass<.95).sum(1)+1,n99=(mass<.99).sum(1)+1,base=(q*(lp-ls)).sum(1)).items():
        for m,v in zip(meta,vec.tolist()):m[key]=v
    for k in ks:
        part=components(lp,ls,order,k)
        ix=order[:,:k]
        mask=torch.zeros_like(s,dtype=torch.bool).scatter_(1,ix,True)
        log_tail_q=lp.masked_fill(mask,-torch.inf).logsumexp(1,keepdim=True)
        log_tail_p=ls.masked_fill(mask,-torch.inf).logsumexp(1,keepdim=True)
        patched=torch.where(mask,lp,ls+log_tail_q-log_tail_p)
        assert ((q*(lp-patched)).sum(1)-part[:,2]).abs().max()<1e-10
        for i,m in enumerate(meta):
            m[str(k)]=[float(q[i,ix[i]].sum()),float(p[i,ix[i]].sum()),float(mask[i,pids[i,:k]].double().mean()),*part[i].tolist()]
    save(D/f'states_{g}_{f}.json',meta)
    with gzip.open(D/f'fits_{g}_{f}.jsonl.gz','wt') as out:
        for n in ['Math','WildChat','Gaussian','Student','Joint']:
            for seed in (seeds if n in ['Gaussian','Student','Joint'] else [0]):
                b=(basis(f'delta_{n}',f) if not seed else
                   basis(f'head{seed}',f) if n=='Joint' else torch.load(cache/f'audit_{n}_{seed}.pt',map_location='cuda')).double()
                for k in (16,64):
                    B=b[:k]
                    for prior in (True,False):
                        for off in range(0,len(meta),8):
                            st=s[off:off+8] if prior else torch.zeros_like(s[off:off+8])
                            tt=t[off:off+8]
                            lq=lp[off:off+8]
                            tic=time.monotonic()
                            c,it,ok,grad,dec=solver(st,tt,B)
                            corr=c@B
                            zz=(st+corr).log_softmax(1)
                            final=(lq.exp()*(lq-zz)).sum(1)
                            init=(lq.exp()*(lq-st.log_softmax(1))).sum(1)
                            assert final.isfinite().all() and (final<=init+1e-9).all()
                            parts=torch.stack([components(lq,zz,order[off:off+8],kk) for kk in ks],1)
                            assert (parts.sum(2)-final[:,None]).abs().max()<1e-9
                            elapsed=time.monotonic()-tic
                            for j,m in enumerate(meta[off:off+8]):
                                row=dict(i=m['i'],index=m['index'],method=n,seed=seed,k=k,prior=prior,initial=init[j].item(),final=final[j].item(),
                                    coeff=c[j].tolist(),norm=c[j].norm().item(),maxlogit=corr[j].abs().max().item(),iterations=it[j].item(),
                                    converged=ok[j].item(),grad=grad[j].item(),decrement=dec[j].item(),batch_seconds_per_state=elapsed/len(c),parts=parts[j].tolist())
                                out.write(json.dumps(row)+'\n')
    save(D/f'time_{g}_{f}.json',dict(seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated()))
if __name__=='__main__':
    torch.set_float32_matmul_precision('highest')
    with torch.inference_mode():
        if sys.argv[1]=='newbases':newbases()
        else:globals()[sys.argv[1]](sys.argv[2],int(sys.argv[3]))
