import unittest
import torch
from head_response import metrics, matched_scores, objective

class GeometryTest(unittest.TestCase):
    def test_response_length_and_cap(self):
        e=torch.tensor([.1,10.],dtype=torch.float64)
        energy=torch.tensor([3.,5.],dtype=torch.float64)
        f,s=metrics(e,energy,(10-3*.1)/2)
        self.assertAlmostEqual(s['condition'],3.)
        self.assertLessEqual(s['length_ratio'],3**.5)
        self.assertAlmostEqual(((f*f*energy*(e+s['ridge'])).sum()/(energy*(e+s['ridge'])).sum()).item(),1.)
        f,_=metrics(torch.ones_like(e),energy,1.)
        torch.testing.assert_close(f,torch.ones_like(f))

    def test_true_kl_and_additive_logit_gauge(self):
        lp=torch.tensor([[.3,.7]],dtype=torch.float64).log()
        delta=torch.tensor([[.1,-.25]],dtype=torch.float64)
        ids=torch.tensor([[0,1]])
        a=torch.tensor([[.05,-.1]],dtype=torch.float64)
        q=(lp+delta).log_softmax(1)
        target=(lp.exp()*(lp-q)).sum().item()
        scores=[]
        for offset in (0.,2.):
            out=matched_scores([(lp,delta+offset,ids,a)],target,.8,objective)
            self.assertAlmostEqual(out['scale'],1.,places=5)
            scores.append(out['gain_kl'][0][0])
        self.assertAlmostEqual(*scores,places=7)
