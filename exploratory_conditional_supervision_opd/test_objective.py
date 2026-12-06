import unittest
import torch
from objective import *


class TestEvents(unittest.TestCase):
    def test_student_prior_and_exact_head(self):
        torch.manual_seed(71)
        s,t=torch.randn(2, 5, 32,dtype=torch.float64)
        ids=s.topk(16).indices
        lp,lq=events(s,ids),events(t,ids)
        c=uniform_head(lp)
        torch.testing.assert_close(c[:,:16].logsumexp(-1),lp[:,:16].logsumexp(-1))
        torch.testing.assert_close(c[:,16],lp[:,16])
        for k in (4,8):
            d=head_reconstruction(lp,lq[:,:k],lq[:,k:].logsumexp(-1,keepdim=True))
            torch.testing.assert_close(d.logsumexp(-1),torch.zeros_like(d[:,0]))
            torch.testing.assert_close(d[:,:k],lq[:,:k])
            torch.testing.assert_close(d[:,k:].log_softmax(-1),lp[:,k:].log_softmax(-1))
            b=basis_rows(torch.randn(16,32),ids,k)
            m=moments(b,lq)
            for prior in (lp,c):
                fit,_,_=reconstruct(prior,b,m)
                torch.testing.assert_close(moments(b,fit),m,atol=1e-10,rtol=1e-10)
                self.assertFalse(fit.requires_grad)

    def test_reconstruction(self):
        torch.manual_seed(42)
        s, t = torch.randn(2, 27, 37, dtype=torch.double)
        ids = s.topk(16).indices
        lp, lq = events(s, ids), events(t, ids)
        self.assertTrue(torch.allclose(lq.exp().sum(-1), torch.ones_like(lq[:, 0])))
        b = basis_rows(torch.randn(16, 37), ids, 16)
        for prior in (lp, uniform_head(lp)):
            fit, err, _ = reconstruct(prior, b, moments(b, lq))
            torch.testing.assert_close(advantage(lp, fit), advantage(lp, lq), atol=1e-8, rtol=1e-8)
        d = head_reconstruction(lp, lq[:, :16], lq[:, 16:])
        torch.testing.assert_close(d, lq)
        s[:, :16] = 200.
        lp = events(s, s.topk(16).indices)
        self.assertTrue(lp[:, 16].isfinite().all())
        self.assertTrue((lp[:, 16] < -190.).all())


if __name__ == '__main__':
    unittest.main()
