"""Full-fold matrix-free Lanczos. Distributed ranks own disjoint trajectories."""
import argparse
import hashlib,json,math,os,time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.func import functional_call
from torch.autograd import forward_ad
from transformers import AutoModelForCausalLM

HERE=Path(__file__).resolve().parent
ROOT=Path('/tmp/opd-student-spectrum')
CA_CAPTURE = Path('/tmp/opd-student-spectrum-ca')
CACHE=Path('/dev/shm/opd-spectrum-krylov')
CACHE.mkdir(exist_ok=True)
BASE='/mnt/data3/ForkAudit/fork-branched-opd/selfrl-opd/student'
ARMS=('A','F','R','M','GC','EC')
def key(x):return hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()
def save_json(path,data):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)

class Operator:
    def __init__(self, ca=False):
        self.ca = ca
        self.arm_names = ("A", "CA") if ca else ARMS
        self.root = CA_CAPTURE if ca else ROOT
        self.rank=int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(self.rank)
        dist.init_process_group('nccl')
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32=True
        self.model=AutoModelForCausalLM.from_pretrained(BASE,dtype=torch.float32,attn_implementation='eager').cuda().eval()
        self.p=dict(self.model.named_parameters())
        batch_path = self.root/'batch.pt' if ca else Path('/dev/shm/opd-param-direction/batch.pt')
        b=torch.load(batch_path,map_location='cpu')
        split=json.loads((HERE.parent/'cross_prompt_gradient/results.json').read_text())['split']
        self.trajs=[[],[]]
        self.size=[0,0]
        self.indices=[[],[]]
        response=b['response_mask'].shape[1]
        self.valid=b['response_mask'].bool()
        self.hashes=[key(x) for x in b['input_ids']]
        for i,rec in enumerate(split):
            f=rec['fold']
            mask=b['attention_mask'][i].bool()
            ids=b['input_ids'][i]
            prompt=ids[:-response][mask[:-response]].long().numpy().astype('<i8').tobytes()
            assert hashlib.sha256(b'20261207:'+prompt).hexdigest()==rec['hash']
            valid=self.valid[i]
            n=int(valid.sum())
            assert rec['positions']==n
            sl=slice(self.size[f],self.size[f]+16*n)
            if len(self.indices[f])%4==self.rank:
                tok=ids[mask].cuda()[None]
                rows=(mask.cumsum(0)[-response:][valid]-2).cuda()
                self.trajs[f].append((tok,rows,b['student_top_k_ids'][i][valid].long().cuda(),sl))
            self.size[f]+=16*n
            self.indices[f].append(i)
        self.ncalls=0

    def labels(self,fold):
        # Only invoked for evaluation; no labels enter Lanczos.
        arms=torch.load(self.root/'arms.pt',map_location='cpu')
        coeff=torch.load(self.root/'coeff.pt')
        lengths=self.valid.sum(1).tolist()
        return {k:torch.cat([v*coeff[self.hashes[i]] for i,v in
                    sorted([(i,arms[k].split(lengths)[i]) for i in self.indices[fold]])]).reshape(-1).cuda()
                for k in self.arm_names}

    def inputs(self,tok):
        n=tok.shape[-1]
        return dict(input_ids=tok,position_ids=torch.arange(n,device='cuda')[None],
                    attention_mask=torch.full((1,1,n,n),torch.finfo(torch.float32).min,device='cuda').triu_(1),
                    use_cache=False)

    def vjp(self,fold,v):
        self.model.zero_grad(set_to_none=True)
        for tok,rows,ids,sl in self.trajs[fold]:
            # Checkpoint the decoder to bound backward activation memory.
            self.model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            self.model.model.train() # configured dropout is zero
            h=self.model.model(**self.inputs(tok))[0][0,rows]
            coeff=v[sl].reshape_as(ids)
            # Stream exact head derivative; avoid retaining a full trajectory x vocabulary graph.
            dh=torch.empty_like(h)
            W=self.model.lm_head.weight
            if W.grad is None:W.grad=torch.zeros_like(W)
            with torch.no_grad():
                for j in range(0,len(h),96):
                    ix=slice(j,j+96)
                    hs=h[ix];a=coeff[ix]
                    dl=(hs@W.T).softmax(-1)*(-a.sum(-1,keepdim=True))
                    dl.scatter_add_(1,ids[ix],a)
                    dh[ix]=dl@W
                    W.grad.addmm_(dl.T,hs)
            h.backward(dh)
            del h,dh
        for p in self.p.values():
            dist.all_reduce(p.grad)
        self.model.model.eval()
        self.model.model.gradient_checkpointing_disable()
        self.ncalls+=1
        return {k:p.grad.detach() for k,p in self.p.items()}

    @torch.no_grad()
    def jvp(self,fold,tang):
        out=torch.zeros(self.size[fold],device='cuda')
        with forward_ad.dual_level():
            p={k:forward_ad.make_dual(w,tang[k]) for k,w in self.p.items()}
            body={k[6:]:w for k,w in p.items() if k.startswith('model.')}
            for tok,rows,ids,sl in self.trajs[fold]:
                h=functional_call(self.model.model,body,(),self.inputs(tok))[0][0,rows]
                target=out[sl].reshape_as(ids)
                for j in range(0,len(h),96):
                    ix=slice(j,j+96)
                    z=h[ix]@p['lm_head.weight'].T
                    lp=z.log_softmax(-1).gather(1,ids[ix])
                    target[ix]=forward_ad.unpack_dual(lp).tangent
        dist.all_reduce(out)
        return out
def norm2(grad):
    return sum(torch.linalg.vector_norm(g,dtype=torch.float64).square() for g in grad.values()).item()

def solve(op,f,device="cuda"):
    start=time.monotonic()
    N=op.size[f]; rank=op.rank
    prefix = 'ca_fold' if op.ca else 'fold'
    cache=CACHE/f'{prefix}{f}.pt'
    if cache.exists():
        data=torch.load(cache,map_location=device)
        qs=list(data['qs'].unbind(0)); z=data['next']; cols=data['cols']; hist=data['hist']
    else:
        qs=[]; cols=[]; hist=[]
        z=torch.randn(N,device=device,generator=torch.Generator(device=device).manual_seed(20261207+f))
        z/=z.double().norm()
    while len(qs)<80:
        q=z; qs.append(q)
        grad=op.vjp(f,q)
        y=op.jvp(f,grad)
        # Scaling/matvec check via <q,JJ' q> = ||J' q||².
        energy=norm2(grad)
        del grad
        adj_error=abs(torch.dot(q.double(),y.double()).item()/energy-1)
        assert adj_error<.01,adj_error
        Q=torch.stack(qs)
        y=y.double()
        co=torch.zeros(len(qs),dtype=torch.double,device=device)
        # Chunk over rows to avoid a large FP64 copy of the Krylov matrix.
        for _ in range(2):
            for j in range(0,len(qs),8):
                block=Q[j:j+8].double()
                val=block@y
                y-=val@block
                co[j:j+8]+=val
        coeff=co.tolist(); beta=y.norm().item()
        z=(y/beta).float()
        cols.append(coeff+[beta])
        m=len(qs)
        H=np.zeros((m,m))
        for j,c in enumerate(cols):
            for i,a in enumerate(c[:m]):
                H[i,j]=H[j,i]=a
        eig,V=np.linalg.eigh(H); eig=eig[::-1].copy(); V=V[:,::-1].copy()
        residual=beta*np.abs(V[-1,:8])/np.maximum(eig[:8],1e-30)
        hist.append(dict(n=m,values=eig[:9].tolist(),residual=residual.tolist(),adjoint_relative=adj_error))
        if not rank:
            print('fold',f,'step',m,'ritz',np.round(eig[:2],1),'residual8',round(max(residual),4),flush=True)
            if m%4==0:
                tmp=cache.with_suffix('.partial')
                torch.save(dict(qs=Q.cpu(),next=z.cpu(),cols=cols,hist=hist),tmp);tmp.replace(cache)
        if m>=16 and max(residual)<.015:break
    test=1-f
    # Right directions are J' u / sigma. Measure their actual Gram matrix
    # via test-independent train JVPs, rather than assuming exact Ritz vectors.
    Y=torch.stack([torch.as_tensor(V[:,j],device=device,dtype=torch.float32)@Q for j in range(8)])
    labels=op.labels(test); train_labels=op.labels(f)
    testnorm={}; projections={a:[] for a in op.arm_names}; fit_gram=[]; verified_residual=[]
    for a,v in labels.items():testnorm[a]=norm2(op.vjp(test,v))
    fit_A=op.vjp(f,train_labels['A'])
    an=math.sqrt(norm2(fit_A)); testA=op.jvp(test,fit_A)/an
    del fit_A
    baseline={a:torch.dot(v.double(),testA.double()).item() for a,v in labels.items()}
    dot = None
    if not op.ca:
        exact_FR=norm2(op.vjp(test,labels['F']+labels['R']))
        dot=(exact_FR-testnorm['F']-testnorm['R'])/2
    # Native loss replays serve as an external precision check.
    for j,yj in enumerate(Y):
        gj=op.vjp(f,yj); nj=math.sqrt(norm2(gj))
        train_out=op.jvp(f,gj)/nj
        verified_residual.append((train_out.double()/nj-yj.double()).norm().item())
        fit_gram.append((Y.double()@train_out.double()).tolist())
        test_out=op.jvp(test,gj)/nj
        del gj
        for a,v in labels.items():projections[a].append(torch.dot(v.double(),test_out.double()).item())
    # Row j gives (u_i' JJ' u_j)/||J'u_j||; its diagonal is ||J'u_j||.
    B=np.array(fit_gram); B/=np.diag(B).copy()[None,:]
    assert np.max(abs(B-np.eye(8)))<.02,B
    def summary(proj):
        projected = {a: float(np.dot(p, p)) for a, p in proj.items()}
        stats = dict(energy_fraction={a: value/testnorm[a] for a, value in projected.items()})
        if op.ca:
            stats['projected_energy'] = projected
        else:
            stats['signed_FR_share'] = float(np.dot(proj['F'],proj['R'])/dot)
        return stats
    results=dict(fit=f,test=test,positions=N//16,ritz_history=hist,verified_eigen_residual=verified_residual,gram=B.tolist(),elapsed=time.monotonic()-start,
          test_norm2=testnorm,label_norm2={a:v.double().square().sum().item() for a,v in labels.items()},
          test_FR_dot=dot,baseline_coefficients=baseline,spectral_coefficients=projections,
          baseline=summary({a:[p] for a,p in baseline.items()}),subspaces={})
    for k in (1,4,8):
        # Cholesky correct small numerical loss of orthogonality.
        chol=np.linalg.cholesky((B[:k,:k]+B[:k,:k].T)/2)
        results['subspaces'][k]=summary({a:np.linalg.solve(chol,ps[:k]) for a,ps in projections.items()})
    if op.ca:
        reference = json.loads((HERE/f'fold{f}.json').read_text())
        results['A_coverage_difference'] = {k: results['subspaces'][int(k)]['energy_fraction']['A'] - space['energy_fraction']['A'] for k, space in reference['subspaces'].items()}
        old = np.asarray(reference['ritz_history'][-1]['values'][:8])
        results['ritz_relative_difference'] = (eig[:8]/old-1).tolist()
    if not rank:save_json(HERE/f'{prefix}{f}.json',results)

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ca', action='store_true')
    ca = parser.parse_args().ca
    op=Operator(ca)
    prefix = 'ca_fold' if ca else 'fold'
    for fold in (0,1):
        if not (HERE/f'{prefix}{fold}.json').exists():solve(op,fold)
    dist.destroy_process_group()
