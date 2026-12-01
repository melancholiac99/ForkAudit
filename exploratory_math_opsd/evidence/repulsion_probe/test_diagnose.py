"""Check the decomposition against autograd of the clipped full-vocabulary loss."""
import unittest
import torch
from diagnose import NAMES, metrics


class Gradients(unittest.TestCase):
    def test_clipped_and_added(self):
        gen=torch.Generator().manual_seed(42)
        logits=torch.randn(64,13,generator=gen,dtype=torch.float64,requires_grad=True)
        lt=torch.randn(64,13,generator=gen,dtype=torch.float64).log_softmax(-1)
        lp=logits.log_softmax(-1)
        q=lt.exp()
        elem=q*(lt-lp)
        n,observed=metrics(lt,lp.detach())
        orig=-torch.autograd.grad(elem.clamp(max=.05).sum(),logits,retain_graph=True)[0]
        mask=elem.detach()>.05
        # An explicit per-row conditional KL gives an independent A gradient.
        loss=logits.sum()*0.
        for i,m in enumerate(mask):
            if m.any():
                lqa=lt[i,m].log_softmax(-1)
                lpa=logits[i,m].log_softmax(-1)
                loss=loss+q[i,m].sum()*(lqa.exp()*(lqa-lpa)).sum()
        added=-torch.autograd.grad(loss,logits)[0]
        for j,subset in enumerate((n>=0,n==0,n>0,n>=2)):
            self.assertAlmostEqual(observed[j,NAMES.index('R_l1')].item(),orig[subset].abs().sum().item(),places=10)
            self.assertAlmostEqual(observed[j,NAMES.index('A_l1')].item(),added[subset].abs().sum().item(),places=10)
        self.assertTrue(torch.equal(added[n<2],torch.zeros_like(added[n<2])))

    def test_no_signal(self):
        lp=torch.zeros(2,8,dtype=torch.float64).log_softmax(-1)
        n,observed=metrics(lp,lp)
        self.assertTrue((n==0).all())
        self.assertEqual(observed[0,NAMES.index('G_l1')],0.)
        self.assertEqual(observed[0,NAMES.index('UG_defined')],0.)


if __name__=='__main__':
    unittest.main()
