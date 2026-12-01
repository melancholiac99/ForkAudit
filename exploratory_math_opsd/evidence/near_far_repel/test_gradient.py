import importlib.util
from pathlib import Path
import math
import unittest
import torch
from objective import T,ARMS,components,rows
spec=importlib.util.spec_from_file_location('historical_lambda',Path(__file__).resolve().parent.parent/'cond_kl/lambda_family/objective.py')
history=importlib.util.module_from_spec(spec)
spec.loader.exec_module(history)

class Grad(unittest.TestCase):
    def test_history_and_all_corners(self):
        torch.manual_seed(42)
        s=torch.randn(401,17,dtype=torch.float64,requires_grad=True)
        t=torch.randn_like(s).requires_grad_()
        u,n,f,h=components(s/T,t)
        self.assertTrue((h['near'].any(-1)&h['far'].any(-1)).any())
        for coef,reference in [(0,u),(1,u+n+f)]:
            loss,_=history.block(s,t,coef)
            raw=torch.autograd.grad(loss,s)[0]
            torch.testing.assert_close(raw,-reference/T,atol=1e-13,rtol=1e-12)
        for arm,(ln,lf) in ARMS.items():
            loss,_,_=rows(s,t,arm,check=True)
            gradient,teacher=torch.autograd.grad(loss.sum(),(s,t),allow_unused=True)
            self.assertIsNone(teacher)
            torch.testing.assert_close(gradient,-(u+ln*n+lf*f)/T,rtol=1e-12,atol=1e-13)
    def test_boundaries(self):
        s=torch.tensor([[90.,0.,-90.],[90.,0.,-90.]],requires_grad=True)
        t=s.detach().clone()
        for m in [torch.ones_like(s,dtype=torch.bool), torch.tensor([[True,False,False]]*2)]:
            u,n,f,h=components(s/T,t,m)
            self.assertFalse(h['valid'].any())
            self.assertTrue(all(x.isfinite().all() and x.abs().sum()==0 for x in [u,n,f,h['pu']]))
        u,n,f,h=components(s/T,t)
        self.assertFalse(h['mask'].any())
        torch.testing.assert_close(u,h['q']-h['p'])
        for arm in ARMS:
            loss,_,_=rows(s,t,arm,check=True)
            self.assertTrue(torch.isfinite(torch.autograd.grad(loss.sum(),s)[0]).all())
        # Perturb a two-token distribution across each strict decision boundary.
        for ratio in [2-1e-7,2+1e-7,math.exp((.05-1e-8)/.6),math.exp((.05+1e-8)/.6)]:
            p=.6/ratio
            z=torch.tensor([[p,1-p]],dtype=torch.float64).log()
            target=torch.tensor([[.6,.4]],dtype=torch.float64).log()*T
            _,_,_,h=components(z,target)
            selected=.6*math.log(ratio)>.05
            self.assertEqual(h['mask'][0,0].item(),selected)
            self.assertEqual(h['near'][0,0].item(),selected and ratio<2)
if __name__=='__main__':unittest.main()
