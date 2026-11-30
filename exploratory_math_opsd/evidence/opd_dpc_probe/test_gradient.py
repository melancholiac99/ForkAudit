import unittest
import torch
from probe import CAPS,TOL,gradients


def checks():
    rng=torch.Generator().manual_seed(42)
    a,b=[(torch.randn(64,257,generator=rng)*3).softmax(-1) for _ in range(2)]
    pair=torch.tensor([[.9,-.9,0.,0.]])
    asymmetric=torch.tensor([[.5,.1,-.3,-.3]])
    for cap in CAPS:
        for g in (a-b,asymmetric,pair,torch.zeros_like(pair)):
            scale,dpc=gradients(g,cap)
            assert torch.isfinite(dpc).all()
            assert dpc.abs().max()<=cap+TOL
            assert (dpc*g>=0).all()
            assert dpc.sum(-1).abs().max()<=TOL
            assert (dpc.abs()<=g.abs()+TOL).all()
            assert (dpc.abs().sum(-1)+TOL>=scale.abs().sum(-1)).all()
        near_equal = torch.tensor([[1e-8, -1.5e-8, 0.]])
        torch.testing.assert_close(gradients(near_equal,cap)[1],near_equal,atol=0,rtol=0)
        scale,dpc=gradients(pair,cap)
        torch.testing.assert_close(dpc,scale,atol=TOL,rtol=0)
        scale,dpc=gradients(asymmetric,cap)
        assert dpc.abs().sum()>scale.abs().sum()


class GradientTests(unittest.TestCase):
    def test_properties(self):
        checks()


if __name__=='__main__':
    unittest.main()
