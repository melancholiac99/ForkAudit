import unittest
import torch
from objective import T,loss_rows


class Objectives(unittest.TestCase):
    def test_both_gradients(self):
        rng=torch.Generator().manual_seed(42)
        for arm in ('OPD-FKL','OPD-RKL32'):
            s,t=[torch.randn((7,113),generator=rng,dtype=torch.float64,requires_grad=True) for _ in range(2)]
            loss=loss_rows(s,t,arm)
            with torch.no_grad():
                p,q=[(x/T).softmax(-1) for x in (s,t)]
                if arm=='OPD-FKL':
                    expected=(q*(q/p).log()).sum(-1)
                    grad=(p-q)/T
                else:
                    ids=p.topk(32).indices
                    p,q=[x.gather(-1,ids) for x in (p,q)]
                    p,q=[x/x.sum(-1,keepdim=True) for x in (p,q)]
                    ratio=(p/q).log()
                    expected=(p*ratio).sum(-1)
                    grad=torch.zeros_like(s).scatter(-1,ids,p*(ratio-expected[:,None])/T)
            loss.sum().backward()
            for a,b in ((loss,expected),(s.grad,grad)):
                torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
            self.assertIsNone(t.grad)
