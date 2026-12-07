import hashlib
import sys
from pathlib import Path
import torch
from objective import basis_rows, reconstruct, uniform_head, moments

SEEDS=tuple(range(11,89,11))
CACHE=Path('/mnt/data3/ForkAudit/teacher-shift-subspace')


@torch.no_grad()
def solve(path):
    ids,s,t=torch.load(path,map_location='cuda')
    s,t=s.double(),t.double()
    prior=uniform_head(s.log_softmax(-1))
    q=t.log_softmax(-1)
    w=s[:,:16].softmax(-1)
    shape=torch.load(CACHE/'audit_Gaussian_11.pt',map_location='cpu').shape
    fits=[]
    details=[]
    for seed in SEEDS:
        file=CACHE/f'audit_Gaussian_{seed}.pt'
        if file.exists():
            table=torch.load(file,map_location='cuda')
        else:
            gen=torch.Generator(device='cuda').manual_seed(seed)
            v=torch.randn(shape[1],64,device='cuda',generator=gen)
            table=torch.linalg.qr(v-v.mean(0)).Q.T.contiguous()
        digest=hashlib.sha256(table[:8].cpu().numpy().tobytes()).hexdigest()
        vals=[]; worst=0.; above=0
        for i in range(0,len(ids),4096):
            sl=slice(i,i+4096)
            b=basis_rows(table,ids[sl],8)
            fit,res,_=reconstruct(prior[sl],b,moments(b,q[sl]))
            assert fit.isfinite().all()
            worst=max(worst,res.max().item());above+=int((res>2e-13).sum())
            vals.append((fit[:,:16]-t[sl,:16]).cpu())
        fits.append(torch.cat(vals))
        details.append(dict(seed=seed,table8_sha256=digest,max_moment_residual=worst,above_tolerance=above))
    errors=torch.stack(fits).cuda()
    z=(errors*w.sqrt()).reshape(8,-1)
    gram=(z@z.T).cpu().tolist()
    adv=(w*(errors+(t[:,:16]-s[:,:16]))).float().cpu()
    assert adv.isfinite().all()
    torch.save(dict(adv=adv,feedback_gram=gram,feedback_A=(w*(t[:,:16]-s[:,:16]).square()).sum().item(),details=details),path)


if __name__=='__main__':
    solve(Path(sys.argv[1]))
