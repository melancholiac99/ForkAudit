"""Quantify whether exchanging ranks changes the effective update at each step."""
import json
import torch
from run import HEAD,HERE,ROOT,SELECTION,directions,dump,read_grad,rownorm,snapshots
from within import hybrid


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    records={}
    for step in (1,25,26):
        parent=1 if step==1 else 25
        ss=snapshots(parent,'cuda')
        meta=json.loads((ROOT/f'formal/snapshots/{parent}/0.json').read_text())
        m=ss[3].get_parameter(HEAD).cuda()
        v=ss[4].get_parameter(HEAD).cuda()
        if step==26:
            clip=json.loads(SELECTION.read_text())['clip_factors'][2]
            grad=-clip*read_grad('B',HEAD)
            b1,b2=meta['betas']
            m=m.lerp(grad,1-b1)
            v=v.mul(b2).addcmul_(grad,grad,value=1-b2)
        dg,da,r=directions(m,v,step,meta)
        g=dg*r
        a=da*r
        s=rownorm(a)
        a*=(rownorm(g)/s.masked_fill(s==0,1)).float()[:,None]
        perm=torch.randperm(g.shape[1],device='cuda',generator=torch.Generator(device='cuda').manual_seed(42))
        sq={'A':0.,'G':0.}
        for start in range(0,len(g),512):
            x,y=g[start:start+512],a[start:start+512]
            for shape,order,orig in [('G','A',x),('A','G',y)]:
                out=hybrid(x,y,shape,order,perm,None)
                sq[shape]+=float((out-orig).norm(dtype=torch.float64))**2
        records[str(step)]={k:(val**.5/r) for k,val in sq.items()}
    dump(HERE/'rank_geometry.json',records)


if __name__=='__main__':
    main()
