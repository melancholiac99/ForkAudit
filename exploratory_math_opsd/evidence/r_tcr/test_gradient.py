import unittest
import torch
from objective import T,rows,FIELDS

class Projection(unittest.TestCase):
    def test_geometry_and_surrogate(self):
        rng=torch.Generator().manual_seed(42)
        for dtype,tol in [(torch.double,2e-12),(torch.float,2e-6)]:
            s=torch.randn(512,19,generator=rng,dtype=dtype,requires_grad=True)
            t=torch.randn(512,19,generator=rng,dtype=dtype,requires_grad=True)
            loss,stats,d,a=rows(s,t)
            lp=(s/T).log_softmax(-1); lq=(t.detach()/T).log_softmax(-1)
            official=(lq.exp()*(lq-lp)).clamp(max=.05).sum()
            old=-T*torch.autograd.grad(official,s)[0]
            p,q=lp.exp().detach(),lq.exp()
            pu=p.masked_fill(a,0); pu=pu/pu.sum(-1,keepdim=True)
            pa=p.masked_fill(~a,0); b=pa.sum(-1,keepdim=True); pa=pa/torch.where(b>0,b,1.)
            w=pu-pa
            qu=q.masked_fill(a,0).sum(-1,keepdim=True)
            gu=q.masked_fill(a,0)-qu*pu
            gg=qu*b*w
            conflict=(stats[:,FIELDS.index('conflict')]>0)
            self.assertTrue(conflict.any() and (~conflict).any() and (a.sum(-1)==1).any() and (a.sum(-1)>1).any())
            for err in [(old-gu-gg).abs().max(),(old[~conflict]-d[~conflict]).abs().max(),
                        ((d-old)*w).sum(-1).abs().max(),(-((d-gu)*gu).sum(-1)).max(),
                        d.sum(-1).abs().max(),(T*torch.autograd.grad(loss.sum(),s)[0]+d).abs().max()]:
                self.assertLess(err.item(),tol)
            self.assertFalse(d.requires_grad or a.requires_grad or stats.requires_grad)
            self.assertIsNone(t.grad)
    def test_empty_and_zero(self):
        s=torch.tensor([[0.,0.]],requires_grad=True)
        for t in (s.detach(),torch.tensor([[.003,0.]])):
            _,_,d,a=rows(s,t)
            self.assertFalse(a.any())
            torch.testing.assert_close(d,(t/T).softmax(-1)-(s.detach()/T).softmax(-1),atol=1e-7,rtol=0)

if __name__=='__main__':unittest.main()
