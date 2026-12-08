import unittest

import torch

from analyze import head_stats, js_terms, metric
from design import routing


class CandidateTest(unittest.TestCase):
    def test_routing(self):
        t = {0:b'a', 1:b'abc', 2:b'abcz', 3:b'z'}
        s = {3:b'a', 4:b'ab', 5:b'z', 6:b'a', 7:b'xx'}
        route,u = routing(t,s)
        self.assertEqual(route,[6,4,4,5])
        self.assertEqual(u,[4,7])

    def test_gradient(self):
        z = torch.tensor([[0., 1., -2., .3]],dtype=torch.float64,requires_grad=True)
        q = torch.tensor([[.2,.6,0.,.2]],dtype=torch.float64)
        p = z.softmax(-1)
        u = [1,2]
        vals,g,v = metric(p.detach(),q,u)
        dense = js_terms(p,q).sum()
        merged = js_terms(p[:,[0,3]],q[:,[0,3]]).sum()+js_terms(p[:,u].sum(),q[:,u].sum())
        # Use the q>0 subset in the reference to avoid autodiff's xlogy at (0,0).
        def reference(p,q):
            m=(p+q)/2
            return ((p*(p/m).log()).sum()+(q[q>0]*(q[q>0]/m[q>0]).log()).sum())/2
        full = reference(p,q)
        coarse = reference(p[:,[0,3]],q[:,[0,3]])+reference(p[:,u].sum()[None],q[:,u].sum()[None])
        self.assertTrue(torch.allclose(dense-merged,vals['removed']))
        self.assertTrue(torch.allclose(g,torch.autograd.grad(full,z,retain_graph=True)[0]))
        self.assertTrue(torch.allclose(v,torch.autograd.grad(full-coarse,z)[0]))

    def test_head(self):
        torch.manual_seed(42)
        g,v,h = [torch.randn(7,n,dtype=torch.float64) for n in (11,11,5)]
        out = head_stats(g,v,h)
        self.assertAlmostEqual(out['relative_removed'], ((v.T@h).norm()/(g.T@h).norm()).item())


if __name__ == '__main__':
    unittest.main()
