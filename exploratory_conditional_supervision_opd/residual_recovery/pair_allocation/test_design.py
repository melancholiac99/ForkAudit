import unittest
import numpy as np
from design import features,fit,grid_and_pool,repair,split

class DesignTest(unittest.TestCase):
    def test_margin_repair_and_sum(self):
        rng=np.random.default_rng(543)
        lp=rng.normal(size=(7,16))-5
        lq=rng.normal(size=lp.shape)-4
        c=rng.normal(size=lp.shape)*.05
        i,j=1,6
        w=np.exp(lp);w/=w.sum(1,keepdims=True)
        for t in range(len(c)):
            d=repair(lp,c,lq,t,i,j)
            a=c[t].copy();a[i]+=d;a[j]-=d
            self.assertAlmostEqual(a.sum(),c[t].sum())
            self.assertAlmostEqual(a[i]/w[t,i]-a[j]/w[t,j],lq[t,i]-lq[t,j]-lp[t,i]+lp[t,j])
            alt=lq.copy();alt[t]+=2;alt[t,9]+=200
            self.assertAlmostEqual(d,repair(lp,c,alt,t,i,j))
    def test_native_ratio_gradient_is_exact_logit_contrast(self):
        import torch
        torch.manual_seed(11)
        w=torch.randn(11,7,dtype=torch.float64,requires_grad=True)
        h=torch.randn(7,dtype=torch.float64)
        logits=w@h
        lp=logits.log_softmax(0)
        ratio=(lp-lp.detach()).exp()
        a=torch.randn(11,dtype=torch.float64)
        b=a.clone();b[1]+=.37;b[5]-=.37
        actual=torch.autograd.grad((ratio*(b-a)).sum(),w,retain_graph=True)[0]
        exact=torch.autograd.grad(.37*(logits[1]-logits[5]),w)[0]
        torch.testing.assert_close(actual,exact)

    def test_pool_and_fold_isolation(self):
        x=np.log(np.full((70,16),.06))
        g,s,k=grid_and_pool(x,7)
        self.assertEqual(len(s),2)
        self.assertTrue((k[:,1]<k[:,2]).all())
        donor,groups=split([dict(prompt=str(i)) for i in range(64)])
        self.assertEqual(len(set(donor+sum(groups,[]))),64)
        self.assertEqual([len(a) for a in groups],[28,28])
    def test_nested_features_and_fit(self):
        lp=np.log(np.array([[.6,.2,.1]+[.001]*13]))
        c=np.zeros_like(lp);k=np.array([[0,0,1],[0,0,2],[0,1,2]])
        x=features(lp,c,lp,lp,k)
        self.assertTrue(np.allclose(x[:,12:],0))
        self.assertTrue(np.allclose(fit([(x,np.ones(3))],17),0))
if __name__=="__main__":
    unittest.main()
