import tempfile
import unittest
from pathlib import Path
import torch
from temporal_replay import accumulate, inverse, load_gradient


class TemporalTest(unittest.TestCase):
    def test_orders_and_weight_initialization(self):
        torch.manual_seed(12)
        beta = .9
        gradients = list(torch.randn(4,5,3).unbind())
        for changing in (False, True):
            grams = [torch.diag(torch.tensor([1., 2., (i+1 if changing else 1)*4.],dtype=torch.double)) for i in range(4)]
            state = (torch.zeros_like(gradients[0]),torch.zeros_like(grams[0]),torch.zeros_like(gradients[0]))
            for g,c in zip(gradients,grams):
                accumulate(state,g,c,beta)
            m,csum,u = state
            weights=[(1-beta)*beta**(3-i) for i in range(4)]
            torch.testing.assert_close(u,sum(w*(g@inverse(c)) for w,g,c in zip(weights,gradients,grams)))
            torch.testing.assert_close(csum/(1-beta**4),sum(w*c for w,c in zip(weights,grams))/sum(weights))
            if changing:
                self.assertGreater((u-m@inverse(csum/(1-beta**4))).norm().item(),1e-4)
            else:
                torch.testing.assert_close(u,m@inverse(grams[0]))

    def test_gradient_shards(self):
        with tempfile.TemporaryDirectory() as dest:
            root=Path(dest)
            (root/'2').mkdir()
            x=torch.arange(12).float()
            for rank,(a,b) in enumerate(((5,12),(0,5))):
                torch.save(dict(shape=[3,4],step=2,start=a,gradient=x[a:b]),root/'2'/f'{rank}.pt')
            torch.testing.assert_close(load_gradient(root,2),x.reshape(3,4))


if __name__=='__main__':unittest.main()
