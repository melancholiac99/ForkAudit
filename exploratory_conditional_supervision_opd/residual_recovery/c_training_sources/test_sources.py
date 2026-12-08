import unittest

import numpy as np
import torch

from engine import first_step
from summarize import detail


class Tests(unittest.TestCase):
    def test_first_step_matches_joint_pytorch_optimizer(self):
        init={'a':torch.tensor([1.,.2,-.3]),'b':torch.tensor([.4,-1.])}
        ascent={'a':torch.tensor([.7,-2.,1e-8]),'b':torch.tensor([0.,.3])}
        out=first_step(init,ascent)
        ref=[v.detach().clone().requires_grad_() for v in init.values()]
        for p,g in zip(ref,ascent.values()):
            p.grad=-g
        torch.nn.utils.clip_grad_norm_(ref,1.)
        opt=torch.optim.AdamW(ref,lr=1e-6,betas=(.9,.999),eps=1e-8,weight_decay=.01,foreach=False)
        opt.step()
        for actual,expected in zip(out.values(),ref):
            torch.testing.assert_close(actual,expected,atol=0,rtol=0)

    def test_strict_reversal_and_dependence(self):
        targets=np.array([[0,1],[0,1],[1,3],[1,5]])
        d=detail(targets,np.array([-1.,-2.,1.,-1.]),np.array([-1.,-1.,1.,0.]),np.array([1.,1.,-1.,1.]))
        self.assertEqual((d['primary_n'],d['primary_positions'],d['primary_questions'],d['opposite_n']),(2,1,1,1))
        self.assertAlmostEqual(d['state_balanced_primary'],1/3)


if __name__=='__main__':unittest.main()
