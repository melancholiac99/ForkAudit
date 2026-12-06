import itertools
import unittest
import torch
from objective import estimate,log_remaining,sample_rows

class ResidualTest(unittest.TestCase):
    def test_exact_moments(self):
        rng=torch.Generator().manual_seed(42)
        p,q=[torch.randn(31,generator=rng,dtype=torch.double).log_softmax(0) for _ in range(2)]
        ids=p.topk(16).indices
        s,t=p[ids],q[ids]
        w=s.softmax(0)
        a=w*(t-s)
        rest=torch.ones(31,dtype=torch.bool)
        rest[ids[:2]]=False
        c,bad=log_remaining(t[:2][None],q[rest].logsumexp(0)[None])
        c-=log_remaining(s[:2][None],p[rest].logsumexp(0)[None])[0]
        b=w*c
        jac=torch.randn(16,9,generator=rng,dtype=torch.double)
        for residual in (False,True):
            u=(a[2:]-(b[2:] if residual else 0))[:,None]*jac[2:]
            hats=[]
            for pair in itertools.combinations(range(2,16),2):
                ix=torch.tensor([pair])
                hats.append(estimate(a[:2][None],a[ix],ix,w[None],c,residual)[0])
            hats=torch.stack(hats)
            torch.testing.assert_close(hats.mean(0),a)
            torch.testing.assert_close(hats[:,:2],a[:2].expand(91,-1))
            torch.testing.assert_close((((hats-a)@jac)**2).sum(1).mean(),84/13*((u-u.mean(0))**2).sum())
            ix=torch.arange(2,16)[None]
            assert torch.equal(estimate(a[:2][None],a[ix],ix,w[None],c,residual),a[None])
        idx=sample_rows(1024,42)
        assert torch.equal(idx,sample_rows(1024,42)) and (idx[:,0]!=idx[:,1]).all()
        l,flag=log_remaining(torch.tensor([[0.,-75.]]),torch.tensor([-50.]))
        assert flag.item() and l.item()==-50.

if __name__=='__main__':
    unittest.main()
