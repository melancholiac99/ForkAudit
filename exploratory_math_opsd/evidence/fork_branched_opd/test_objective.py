import unittest

import torch
from objective import T, first_fork, splice, union_rkl32_rows


class UnionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_identical_support(self):
        s = torch.randn(5, 83, requires_grad=True)
        t = s.detach() * 0.7
        idx = s.detach().topk(32).indices
        lp, lq = [(x.gather(-1, idx) / T).log_softmax(-1) for x in (s, t)]
        expected = (lp.exp() * (lp - lq)).sum(-1)
        got = union_rkl32_rows(s, t)
        torch.testing.assert_close(got, expected, atol=1e-6, rtol=0)
        a, b = [torch.autograd.grad(x.sum(), s)[0] for x in (got, expected)]
        torch.testing.assert_close(a, b, atol=1e-6, rtol=0)

    def test_reference_gradient(self):
        s = torch.randn(12, 100, requires_grad=True)
        t = torch.randn_like(s).requires_grad_()
        got = union_rkl32_rows(s, t)
        got.sum().backward()
        for i in range(len(s)):
            ids = sorted(set(s[i].topk(32).indices.tolist()) | set(t[i].topk(32).indices.tolist()))
            lp, lq = [(x[i, ids].detach() / T).log_softmax(-1) for x in (s,t)]
            delta = lp-lq
            kl = (lp.exp()*delta).sum()
            grad = torch.zeros_like(s[i])
            grad[ids] = lp.exp()*(delta-kl)/T
            torch.testing.assert_close(got[i], kl, atol=1e-6, rtol=0)
            torch.testing.assert_close(s.grad[i], grad, atol=1e-6, rtol=0)
        self.assertIsNone(t.grad)

    def test_teacher_exclusive(self):
        s = torch.arange(70.).div(10).requires_grad_()
        t = -s.detach()
        union_rkl32_rows(s[None], t[None]).backward()
        self.assertTrue(s.grad.isfinite().all())
        self.assertNotEqual(s.grad[t.argmax()].item(), 0)

    def test_fork(self):
        y = [10, 11, 12, 13]
        for regrets, expected in [([4,4.1,9,0],[10,99]),([0]*4,y),([5,0,0,0],[99])]:
            self.assertEqual(splice(y, first_fork(torch.tensor(regrets)), [99]), expected)

if __name__ == '__main__':
    unittest.main()
