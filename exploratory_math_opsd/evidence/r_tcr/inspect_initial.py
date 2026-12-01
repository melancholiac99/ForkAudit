"""Attribute each failed numerical check to its individual residual."""
import torch
import json
from objective import FIELDS
from train import WORK,HERE

rows=[]
for f in sorted((WORK/'preflight-failures').glob('initial-rank-*.pt')):
    blob=torch.load(f,weights_only=True)
    for z,t,m,s in zip(blob['z'],blob['t'],blob['mask'],blob['stats']):
        vals=dict(zip(FIELDS,s.tolist()))
        lp=z.double().log_softmax(-1);lq=t.double().log_softmax(-1)
        q=lq.exp();p=lp.exp()
        qp=q[~m].sum()
        b=p[m].sum()
        pu=torch.zeros_like(p); pu[~m]=lp[~m].softmax(-1)
        pa=torch.zeros_like(p); pa[m]=lp[m].softmax(-1)
        w=pu-pa; gu=q.masked_fill(m,0)-qp*pu if m.any() else q-p
        gg=qp*b*w
        perp=gu-gu.dot(w)/w.dot(w)*w
        v=gg+vals['coef']*perp
        eps=torch.finfo(z.double().dtype).eps
        row=dict(rank=f.stem,mask_size=int(m.sum()),**vals,
                 denominator_floor=float(64*eps*gu.dot(gu)),migration_tol=float(64*eps*w.norm()*(gg.norm()+v.norm())),
                 fit_tol=float(64*eps*gu.norm()*v.norm()),zero_sum_tol=float(64*eps*(1+(gu+v).abs().sum())),
                 original_identity_error=float(((gu+gg)-(q.masked_fill(m,0)-qp*p if m.any() else q-p)).abs().max()),
                 original_identity_tol=64*eps,group_norm=float(gg.norm()),fit_norm=float(gu.norm()),w_norm=float(w.norm()))
        rows.append(row)
print(json.dumps(rows,indent=2))
(HERE/'initial_failure.json').write_text(json.dumps(rows,indent=2)+'\n')
