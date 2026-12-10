from pathlib import Path
import sys,json
import numpy as np
import torch
from calibrate import HERE
sys.path.insert(0,str(HERE.parent))
from evaluate import CACHE,load_model
from inputs import forward
from functional import components
root=HERE.parents[1]
sys.path.insert(0,str(root))
from objective import basis_rows,uniform_head,moments,reconstruct
sys.path.insert(0,str(root/'mechanism'))
from directions import noise

def with_tail(lp):
    return torch.cat([lp,torch.log((-torch.expm1(lp.logsumexp(-1,keepdim=True))).clamp_min(1e-300))],-1)

def residual(y,x):
    return y-x@np.linalg.lstsq(x,y,rcond=None)[0]

def main():
    torch.set_float32_matmul_precision('highest')
    data=torch.load('/mnt/data5/ForkAudit/pc-fusion/Base.pt')
    assert len(data)==len(set(r['id'] for r in data))==64
    names=[f'model.layers.{i}.{m}.weight' for i in (0,13,27) for m in ('self_attn.q_proj','self_attn.v_proj','mlp.down_proj')]
    model=load_model('Base');model.requires_grad_(False)
    params=[dict(model.named_parameters())[n].requires_grad_(True) for n in names]
    axes=[];energy=[]
    for name in names:
        f=torch.load(CACHE/'rows'/(name+'.pt'),mmap=True)
        axes.append([x[:,:16].contiguous().cuda() for x in f['axes64']])
        energy.append(np.log(f['plain'][:16].double().numpy()))
    table=torch.load('/mnt/data3/ForkAudit/teacher-shift-subspace/audit_Gaussian_11.pt',map_location='cuda')
    gen=torch.Generator(device='cuda').manual_seed(20261207)
    projected=[]
    for row in data:
        ids=row['ids'].cuda();lp=row['lp'].double().cuda();lq=row['lq'].double().cuda()
        s=with_tail(lp).log_softmax(-1);q=with_tail(lq).log_softmax(-1)
        b=basis_rows(table,ids,8)
        fit,_,_=reconstruct(uniform_head(s),b,moments(b,q))
        w=lp.softmax(-1);a=w*(lq-lp);c=w*(fit[:,:16]-lp)
        mass,ent,rest=components(lp,a)
        g=noise(a,c,s,gen)[0]
        z=forward(model,row); logp=z.gather(-1,ids)-z.logsumexp(-1,keepdim=True)
        group=[]
        for k,feedback in enumerate([a,c,g,mass+ent,a-ent]):
            grads=torch.autograd.grad((logp*feedback).sum(-1).mean(),params,retain_graph=k<4)
            group.append(torch.stack([(u*(grad@v)).sum(0) for grad,(u,v) in zip(grads,axes)]).detach().cpu().numpy())
        projected.append(group)
    arr=np.asarray(projected,dtype=float)
    halves=np.random.default_rng(20261212).permutation(64).reshape(2,32)
    np.savez_compressed(HERE/'prompt_projections.npz',projections=arr,log_sigma=energy,halves=halves,ids=[str(r['id']) for r in data],modules=names)
    folds=[];signals=[];features=[]
    for half in halves:
        v=arr[half].mean(0);v/=np.sqrt((v*v).mean(-1,keepdims=True)).clip(1e-30)
        signals.append(v[0]);scores=[];xs=[]
        for m,e in enumerate(energy):
            x=np.stack([np.ones(16),e,e**2,v[0,m]],1)
            xs.append(x);scores.append(residual(v[1:,m].mean(0),x))
        folds.append(np.array(scores));features.append(np.array(xs))
    def rho(a,b): return (a*b).sum(-1)/np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
    obs=rho(*folds);rng=np.random.default_rng(42);null=[]
    for _ in range(2000):
        ix=np.arange(16).reshape(1,8,2)^rng.integers(0,2,(9,8,1))
        perm=np.take_along_axis(folds[1],ix.reshape(9,16),axis=1)
        null.append(np.median(rho(folds[0],perm)))
    prediction=[]
    for j in range(2):
        errors=[0.,0.]
        for m in range(9):
            train=np.arange(9)!=m
            for t,x in enumerate([features[j],np.concatenate([features[j],folds[j][:,:,None]],axis=-1)]):
                y=signals[1-j];coef=np.linalg.lstsq(x[train].reshape(-1,x.shape[-1]),y[train].flatten(),rcond=None)[0]
                errors[t]+=((y[m]-x[m]@coef)**2).sum()
        prediction.append(1-errors[1]/errors[0])
    out=dict(modules=names,correlation=obs.tolist(),median=float(np.median(obs)),adjacent_shuffle_95=np.quantile(null,[.025,.975]).tolist(),relative_mse_reduction=prediction)
    (HERE/'stability.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
