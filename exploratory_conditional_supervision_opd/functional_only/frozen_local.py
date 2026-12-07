import json
import sys
from pathlib import Path
import torch
from functional import components
from objective import basis_rows, moments, reconstruct, uniform_head


def run(source, destination):
    ids, s, t, native = torch.load(source,map_location='cuda')
    table = torch.load('/mnt/data3/ForkAudit/teacher-shift-subspace/audit_Gaussian_11.pt',map_location='cuda')
    stats = {}
    max_moment = 0.
    numeric = {}
    for ids,s,t,native in zip(*(x.split(4096) for x in (ids,s,t,native)), strict=True):
        s,t=s.double(),t.double()
        b = basis_rows(table,ids,8)
        fit,res,_ = reconstruct(uniform_head(s.log_softmax(-1)), b, moments(b,t.log_softmax(-1)))
        assert fit.isfinite().all()
        max_moment=max(max_moment,res.max().item())
        a = components(s[:,:16],native)
        w = s[:,:16].softmax(-1)
        h = -w*(w.log()-(w*w.log()).sum(-1,keepdim=True))
        for precision in (torch.float64, native.dtype):
            delta = (a[0]+a[1]).to(precision).double()-native.double()
            dmu = delta.sum(-1,keepdim=True)
            ds = delta - s[:,:16].exp()*dmu
            for band,keep in [('all',w[:,0]>=0),('sharp',w.max(-1).values>.99),
                              ('near_uniform',w.max(-1).values<.075)]:
                if not keep.any():
                    continue
                dest = numeric.setdefault(f'{precision}/{band}',dict(rows=0,abs_mu=0.,abs_entropy=0.))
                dest['rows'] += int(keep.sum())
                dest['abs_mu']=max(dest['abs_mu'],dmu[keep].abs().max().item())
                dest['abs_entropy']=max(dest['abs_entropy'],(ds*h).sum(-1)[keep].abs().max().item())
            torch.testing.assert_close(dmu,torch.zeros_like(dmu),atol=2e-12 if precision==torch.float64 else 1e-5,rtol=0)
            torch.testing.assert_close((ds*h).sum(-1),torch.zeros_like(dmu[:,0]),atol=2e-12 if precision==torch.float64 else 1e-5,rtol=0)
        c = components(s[:,:16],s[:,:16].softmax(-1)*(fit[:,:16]-s[:,:16]))
        agree = t[:,:16].argmax(-1)==s[:,:16].argmax(-1)
        for label,mask in [('all',torch.ones_like(agree)),('agree',agree),('conflict',~agree)]:
            out=stats.setdefault(label,dict(positions=0))
            out['positions']+=int(mask.sum())
            for key,x in zip(('mass','entropy','residual','relative','A_adv','mass_error','entropy_error','residual_error'),
                             (*a,a[1]+a[2],native,*(v-u for u,v in zip(a,c)))):
                out[key]=out.get(key,0.)+x[mask].double().square().sum().item()
    for out in stats.values():
        out['removed_fraction']=out['residual']/out['relative']
    Path(destination).write_text(json.dumps(dict(strata=stats,max_moment_residual=max_moment,numeric=numeric),allow_nan=False))


if __name__=='__main__':
    run(*sys.argv[1:])
