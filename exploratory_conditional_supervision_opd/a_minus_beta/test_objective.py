import sys,tempfile
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'functional_only'))
import torch
from runtime import apply
from functional import components

def test():
    rng=torch.Generator().manual_seed(42)
    z=torch.randn(4,6,21,generator=rng,dtype=torch.float64)
    z[0,0]=0
    z[0,1]*=50
    s=z.log_softmax(-1)[...,:16]
    t=torch.randn(z.shape,generator=rng,dtype=z.dtype).log_softmax(-1)[...,:16]
    a=s.softmax(-1)*(t-s)
    mask=torch.arange(24).view(4,6)%3!=2
    b=SimpleNamespace(batch=dict(response_mask=mask,student_top_k_log_probs=s))
    with tempfile.TemporaryDirectory() as d:
        out=apply(b,a,1,'A-minus-beta',d)
        assert out[~mask].count_nonzero()==0
        assert apply(b,a*0,1,'zero',d).count_nonzero()==0
    m,e,r=components(s[mask],a[mask])
    torch.testing.assert_close(out[mask],m+r)
    torch.testing.assert_close(out[mask].sum(-1),a[mask].sum(-1))
    lp=s[mask].log_softmax(-1); w=lp.exp()
    h=-w*(lp-(lp*w).sum(-1,keepdim=True))
    torch.testing.assert_close(((out[mask]-m)*h).sum(-1),torch.zeros_like(m[:,0]),atol=1e-12,rtol=0)
    print('PASS A-minus-beta: mu, residual, zero entropy projection, padding, uniform, sharp, q=p')
if __name__=='__main__':test()
