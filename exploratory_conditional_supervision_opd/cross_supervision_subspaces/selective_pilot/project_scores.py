import json,sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'power_pilot'))
from stability import CACHE,load_model,forward,with_tail,basis_rows,uniform_head,moments,reconstruct,noise

def main():
    torch.set_float32_matmul_precision('highest')
    rows=torch.load('/mnt/data5/ForkAudit/pc-fusion/Base.pt')
    model=load_model('Base').requires_grad_(False)
    modules={n:m for n,m in model.named_modules() if '.layers.' in n and n.endswith('_proj')}
    assert len(modules)==196
    names=list(modules);energy=[]; embedded=[]; projections={}
    model.model.embed_tokens.register_forward_hook(lambda m,x,out: embedded.append(out.detach().requires_grad_()) or embedded[-1])
    for name,mod in modules.items():
        f=torch.load(CACHE/'rows'/(name+'.weight.pt'),mmap=True)
        u,v=[x[:,:16].contiguous().cuda() for x in f['axes64']]
        energy.append(np.log(f['plain'][:16].double().numpy()))
        def hook(m,x,y,key=name,left=u,right=v):
            proj=x[0].detach()@right
            def back(d):
                projections[key]=((d.detach()@left)*proj).sum(dim=(0,1))
            y.register_hook(back)
        mod.register_forward_hook(hook)
    table=torch.load('/mnt/data3/ForkAudit/teacher-shift-subspace/audit_Gaussian_11.pt',map_location='cuda')
    gen=torch.Generator(device='cuda').manual_seed(20261207)
    all_rows=[]
    for row in rows:
        embedded.clear();ids=row['ids'].cuda();lp=row['lp'].double().cuda();lq=row['lq'].double().cuda()
        s=with_tail(lp).log_softmax(-1);q=with_tail(lq).log_softmax(-1)
        basis=basis_rows(table,ids,8);fit,_,_=reconstruct(uniform_head(s),basis,moments(basis,q))
        w=lp.softmax(-1);a=w*(lq-lp);g=noise(a,w*(fit[:,:16]-lp),s,gen)[0]
        z=forward(model,row);logp=z.gather(-1,ids)-z.logsumexp(-1,keepdim=True)
        vals=[]
        for k,fb in enumerate([a,g]):
            projections.clear()
            torch.autograd.grad((logp*fb).sum(-1).mean(),embedded,retain_graph=k==0)
            vals.append(torch.stack([projections[n] for n in names]).cpu().numpy())
        all_rows.append(vals)
    v=np.array(all_rows,dtype=float)
    ref=np.load(HERE.parent/'power_pilot/prompt_projections.npz')
    idx=[names.index(n.removesuffix('.weight')) for n in ref['modules']]
    np.testing.assert_array_equal(ref['ids'],[str(r['id']) for r in rows])
    old=ref['projections'][:,[0,2]]
    error=np.linalg.norm(v[:,:,idx]-old)/np.linalg.norm(old)
    assert error<1e-4,error
    np.savez_compressed(HERE/'projections.npz',values=v,modules=names,log_sigma=energy,ids=ref['ids'],relative_error=error)
if __name__=='__main__':main()
