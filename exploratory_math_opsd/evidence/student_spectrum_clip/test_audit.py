import unittest

import numpy as np
import torch

from replay import row_losses
from report import pool,summarize


class AuditTest(unittest.TestCase):
    def test_native_targets(self):
        g=torch.Generator().manual_seed(42)
        z=torch.randn(7,19,generator=g,requires_grad=True)
        t=torch.randn(7,19,generator=g)*3
        p=(z/1.1).softmax(-1).detach()
        q=(t/1.1).softmax(-1)
        keep=q*(q.log()-p.log())<=.05
        mass=(q*keep).sum(-1,keepdim=True)
        full=p-q
        part=mass*p-q*keep
        expected=(full,part,full-part,part/mass,mass*full)
        for loss,grad in zip(row_losses(z,t),expected):
            actual=torch.autograd.grad(loss,z,retain_graph=True)[0]
            torch.testing.assert_close(actual,grad/1.1,atol=2e-6,rtol=2e-5)

    def test_difference_and_energy_pool(self):
        rng=np.random.default_rng(41)
        g=rng.normal(size=(5,50)); v=rng.normal(size=50);v/=np.linalg.norm(v)
        s=summarize(g@g.T,g@v)
        d=g[3]-g[1]
        self.assertAlmostEqual(s['target-retained']['coverage'],(v@d)**2/(d@d))
        t=summarize((2*g)@(2*g.T),2*g@v)
        self.assertAlmostEqual(pool([s,t])['removed']['projected_energy'],5*s['removed']['projected_energy'])


if __name__=='__main__':
    unittest.main()
