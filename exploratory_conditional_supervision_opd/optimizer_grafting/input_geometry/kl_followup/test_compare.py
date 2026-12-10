import unittest
import numpy as np
import torch
from compare import readout, solve

class MatchedKL(unittest.TestCase):
    def test_scalar_recovery_independent_of_teacher(self):
        q=torch.tensor([[.2,.5,.3]],dtype=torch.float64)
        d=torch.tensor([[.1,-.2,.3]],dtype=q.dtype)
        d-=torch.sum(q*d)
        ix=torch.tensor([[0,2]])
        adv=torch.tensor([[.1,-.04]],dtype=q.dtype)
        def cache(scale,labels):
            return [(q.log(),d*scale,(d*scale).gather(1,ix),labels)]
        ref=readout(cache(1,adv),1)
        for labels in (adv,-10*adv):
            k,res=solve(cache(8,labels),ref[0,1],1.)
            self.assertAlmostEqual(k,1/8,places=6)
            self.assertAlmostEqual(res[0,1],ref[0,1],places=8)
        np.testing.assert_allclose(readout(cache(8,adv),1/8)[:,:2],ref[:,:2])

    def test_rank_direction(self):
        torch.manual_seed(42)
        v=torch.randn(9,dtype=torch.float64);v/=v.norm()
        m=torch.randn(6,9,dtype=v.dtype)
        new=m-(2/3)*torch.outer(m@v,v)
        torch.testing.assert_close(new@v,m@v/3)
        perpendicular=torch.eye(9,dtype=v.dtype)-torch.outer(v,v)
        torch.testing.assert_close(new@perpendicular,m@perpendicular)
