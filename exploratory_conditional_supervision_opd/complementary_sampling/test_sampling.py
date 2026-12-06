import itertools
import unittest
import numpy as np
from sampling import ARMS,group_positions,mask_ranks


class SamplingTest(unittest.TestCase):
    def test_sampling(self):
        rng=np.random.default_rng(8)
        ids=rng.integers(0,5,(203,16))
        w=np.ones_like(ids)/16
        for arm in ARMS:
            counts=np.zeros(16)
            for seed in range(1500):
                groups,tail,_=group_positions(ids,w,seed,arm=='C-Similar')
                np.testing.assert_array_equal(np.sort(np.r_[groups.ravel(),tail]),np.arange(len(w)))
                mask=mask_ranks(len(w),groups,tail,arm,seed)
                counts+=mask[0]
            self.assertLess(max(abs(counts/1500-.25)),.05)

    def test_exact_variance(self):
        # Each row is an equiprobable 4-subset. All disjoint ordered pairs have equal probability.
        v=np.random.default_rng(19).normal(size=(4,16,3))
        x=v-v.mean(axis=1,keepdims=True)
        subs=np.array(list(itertools.combinations(range(16),4)))
        support=(1<<subs).sum(axis=1)
        e=4*x[:,subs].sum(axis=2)
        diag=(e**2).sum(-1).mean(1).sum()
        self.assertAlmostEqual(diag,48/15*(x*x).sum())
        disjoint=(support[:,None]&support[None,:])==0
        self.assertTrue(np.all(disjoint.sum(1)==495))
        cross=0.
        for a,b in itertools.combinations(range(4),2):
            cross+=2*(e[a] @ e[b].T)[disjoint].mean()
        target=16/15*sum(((x[a]-x[b])**2).sum() for a,b in itertools.combinations(range(4),2))
        self.assertAlmostEqual(diag+cross,target)

    def test_full_support(self):
        import torch
        z=torch.randn(4,19,dtype=torch.double,requires_grad=True)
        lp=z.log_softmax(-1).topk(16).values
        a=(lp.softmax(-1)*(torch.randn_like(lp)-lp)).detach()
        def grad(adv):
            loss=-(adv*(lp-lp.detach()).exp()).sum(-1).mean()
            return torch.autograd.grad(loss,z,retain_graph=True)[0]
        self.assertTrue(torch.equal(grad(a),grad(a*torch.ones_like(a)*(16/16))))


if __name__=='__main__':
    unittest.main()
