import unittest
import torch
from objective import T, loss_rows, prefix_weights, regret, weighted_rows


class TestFC(unittest.TestCase):
    def test_timing(self):
        r = torch.tensor([1., 4., 6., 2., 4.])
        torch.testing.assert_close(prefix_weights(r, [5]), torch.tensor([0.,0.,0.,-.5,-.5]).exp(), atol=0, rtol=0)

    def test_isolation(self):
        weights = prefix_weights(torch.tensor([500., 0., 1., 2.]), [2,2])
        self.assertLess(weights[1], 1.)
        self.assertTrue((weights[2:] == 1).all())

    def test_loss_and_gradients(self):
        gen = torch.Generator().manual_seed(42)
        s = torch.randn(12,17,generator=gen,requires_grad=True)
        t = torch.randn(12,17,generator=gen,requires_grad=True)
        def grad(x):
            return torch.autograd.grad(x,s,retain_graph=True)[0]
        loss = loss_rows(s,t,'OPD-FKL')
        def normalized(w):
            return weighted_rows(loss,w).sum()/w.sum()
        ones = prefix_weights(torch.full((12,),4.),[7,5])
        torch.testing.assert_close(normalized(ones),loss.mean(),atol=1e-6,rtol=0)
        torch.testing.assert_close(grad(normalized(ones)),grad(loss.mean()),atol=1e-6,rtol=0)
        tokens=t.detach().argmin(-1)
        r=regret(t*7,tokens)
        self.assertGreater(int((r>4).sum()), 1)
        w=prefix_weights(r,[7,5])
        self.assertFalse(w.requires_grad)
        a,b=normalized(w),normalized(w*.5)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        torch.testing.assert_close(grad(a),grad(b),rtol=0,atol=0)
        expected=(w/w.sum())[:,None]*((s/T).softmax(-1)-(t/T).softmax(-1))/T
        torch.testing.assert_close(grad(a),expected,atol=1e-6,rtol=0)
        self.assertIsNone(torch.autograd.grad(a,t,allow_unused=True)[0])
