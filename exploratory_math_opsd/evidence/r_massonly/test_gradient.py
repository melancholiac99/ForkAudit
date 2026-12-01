import unittest
import torch
from objective import T,rows,directions

class MassOnly(unittest.TestCase):
    def verify(self,s,t,tol):
        s=s.requires_grad_()
        t=t.requires_grad_()
        z=s/T
        lp=z.log_softmax(-1)
        lq=(t.detach()/T).log_softmax(-1)
        official=(lq.exp()*(lq-lp)).clamp(max=.05).sum()
        ref=-T*torch.autograd.grad(official,s)[0]
        loss,stats,d,mask=rows(s,t)
        _,old,v,g,w,a,_,_=directions(z,t/T)
        torch.testing.assert_close(ref,old,rtol=tol,atol=tol)
        torch.testing.assert_close((w*v).sum(-1),(w*g).sum(-1),rtol=tol,atol=tol)
        self.assertLess(v.sum(-1).abs().max(),tol)
        self.assertLess(d.sum(-1).abs().max(),tol)
        torch.testing.assert_close(-T*torch.autograd.grad(loss.sum(),s)[0],d,rtol=tol,atol=tol)
        self.assertFalse(d.requires_grad or mask.requires_grad or stats.requires_grad)
        self.assertIsNone(t.grad)
        for zz,vv,aa in zip(z,v,a):
            for group in (aa,~aa):
                if group.any():
                    self.assertTrue((vv[group]==vv[group][0]).all())
                    torch.testing.assert_close((zz+1.7*vv)[group].softmax(-1),zz[group].softmax(-1),rtol=tol,atol=tol)
            if aa.any():
                def odds(y):return y[~aa].logsumexp(0)-y[aa].logsumexp(0)
                torch.testing.assert_close(odds(zz+1.7*vv)-odds(zz),1.7*(vv[~aa][0]-vv[aa][0]),atol=tol,rtol=tol)
        self.assertTrue(torch.isfinite(stats).all())
        return d,a
    def test_random(self):
        gen=torch.Generator().manual_seed(42)
        for dt,tol in [(torch.float64,1e-12),(torch.float32,3e-6)]:
            _,a=self.verify(*[torch.randn(75,37,dtype=dt,generator=gen) for _ in range(2)],tol)
            student = torch.zeros(2, 8, dtype=dt)
            teacher = student.clone()
            teacher[0, 0] = 6
            teacher[1, :2] = 6
            _, fixed = self.verify(student, teacher, tol)
            self.assertEqual(fixed.sum(-1).tolist(), [1, 2])
    def test_empty_and_tiny(self):
        s=torch.tensor([[0.,0.],[-1000.,0.],[0.,-1000.]])
        t=torch.tensor([[.001,0.],[0.,-1000.],[0.,-1001.]])
        d,a=self.verify(s,t,3e-6)
        self.assertFalse(a[0].any())
        torch.testing.assert_close(d[0],(t[0]/T).softmax(-1)-(s[0]/T).softmax(-1),rtol=0,atol=1e-7)

if __name__=='__main__':unittest.main()
