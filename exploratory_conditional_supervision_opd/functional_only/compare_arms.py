"""Post-registration, forward-free comparison on the archived common first batch."""
import json
import sys
from pathlib import Path
import torch
from functional import components
from launch import HERE,VOL
sys.path.extend([str(HERE.parent),str(HERE.parent/'mechanism')])
from objective import basis_rows,moments,reconstruct,uniform_head
from directions import noise,entropy_terms


@torch.no_grad()
def compare():
    path=VOL/'conditional-supervision/B/smoke/diagnostic_input.pt'
    ids,s,t=torch.load(path,map_location='cpu')
    assert len(ids)==129979
    table=torch.load('/mnt/data3/ForkAudit/teacher-shift-subspace/audit_Gaussian_11.pt',map_location='cuda')
    gen=torch.Generator(device='cuda').manual_seed(20261208)
    result={}
    for ids,s,t in zip(*(v.split(4096) for v in (ids,s,t)),strict=True):
        ids,s,t=ids.cuda(),s.cuda().double(),t.cuda().double()
        w=s[:,:16].softmax(-1)
        a=w*(t[:,:16]-s[:,:16])
        l=s.log_softmax(-1)
        b=basis_rows(table,ids,8)
        fit=reconstruct(uniform_head(l),b,moments(b,t.log_softmax(-1)))[0]
        c=w*(fit[:,:16]-s[:,:16])
        h=w*entropy_terms(s)[1]
        arms={'A':a,'C':c,'G':noise(a,c,l,gen)[0],'E':c-h}
        ref=components(s[:,:16],a)
        for arm,adv in arms.items():
            current=components(s[:,:16],adv)
            if arm=='E':
                mc,ec,rc=components(s[:,:16],c)
                for x,y in zip(current,(mc,ec-h,rc)):
                    torch.testing.assert_close(x,y,rtol=2e-11,atol=2e-12)
            for key,x,y in zip(('mass','entropy','residual'),ref,current):
                row=result.setdefault(arm,{}).setdefault(key,{'reference_energy':0.,'energy':0.,'error_energy':0.,'dot':0.})
                for n,val in [('reference_energy',x.square()),('energy',y.square()),('error_energy',(x-y).square()),('dot',x*y)]:
                    row[n]+=val.sum().item()
    for arm,cols in result.items():
        for row in cols.values():
            row['relative_error']=(row['error_energy']/row['reference_energy'])**.5
            row['cosine']=row['dot']/(row['reference_energy']*row['energy'])**.5
    (HERE/'historical_arms_base.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    compare()
