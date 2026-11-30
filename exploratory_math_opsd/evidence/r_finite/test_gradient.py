import ast
from pathlib import Path
import unittest

import torch
from torch.nn import functional as F
from objective import correction,T,CAP

# Use the exact upstream R implementation for both the training-side comparison and tests.
src=Path('/mnt/data/ForkAudit/math-opsd/source/opsd_trainer.py')
node=next(n for n in ast.walk(ast.parse(src.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='generalized_jsd_loss')
node.decorator_list=[]
ns={'torch':torch,'F':F}
exec(compile(ast.Module(body=[node],type_ignores=[]),str(src),'exec'),ns)
original=ns['generalized_jsd_loss']


def loss(s,t,b):
    ext,stats,a=correction(s,t,b)
    r=original(student_logits=s.float(),teacher_logits=t.detach().float(),beta=0,temperature=T,token_clip=CAP,reduction='sum')
    return r+ext.sum(),stats,a


class GradientTests(unittest.TestCase):
    def test_analytic_and_isolation(self):
        rng=torch.Generator().manual_seed(42)
        s,t,b=[torch.randn(20,97,generator=rng,requires_grad=True) for _ in range(3)]
        v,stats,a=loss(s,t,b)
        v.backward()
        with torch.no_grad():
            p,q,p0=[(x.double()/T).softmax(-1) for x in (s,t,b)]
            qu=(q*~a).sum(-1,keepdim=True)
            mass=(p*a).sum(-1,keepdim=True)
            b0=(p0*a).sum(-1,keepdim=True)
            pu=p*~a/(p*~a).sum(-1,keepdim=True)
            pa=p*a/mass.clamp_min(1e-300)
            direction=q*~a-qu*pu+qu*(2*mass-b0)*(pu-pa)
            torch.testing.assert_close(-s.grad.double()*T,direction,atol=8e-7,rtol=2e-5)
        self.assertFalse(a.requires_grad or stats.requires_grad)
        self.assertIsNone(t.grad)
        self.assertIsNone(b.grad)

    def test_initial(self):
        s=torch.tensor([[1.,-2.,4.]],requires_grad=True)
        t=-s.detach()
        v,_,a=loss(s,t,s.detach())
        self.assertTrue(a.any())
        grad=torch.autograd.grad(v,s)[0]
        r=original(s,t,beta=0,temperature=T,reduction='sum',token_clip=CAP)
        torch.testing.assert_close(grad,torch.autograd.grad(r,s)[0],atol=1e-6,rtol=1e-5)

    def test_restore(self):
        s=torch.tensor([[-4.,0.,1.]],requires_grad=True)
        b=torch.tensor([[2.,0.,1.]])
        t=torch.tensor([[1.,0.,1.]])
        v,stats,a=loss(s,t,b)
        self.assertLess(stats[0,3].item(),0)
        self.assertGreater((-torch.autograd.grad(v,s)[0])[a].sum().item(),0)

    def test_empty(self):
        s=torch.tensor([[1.,2.,3.]],requires_grad=True);t=s.detach()+torch.tensor([[.01,0.,0.]])
        v,stats,a=loss(s,t,-t)
        self.assertFalse(a.any())
        self.assertEqual(stats[0,-1].item(),0)
        r=original(s,t,beta=0,temperature=T,reduction='sum')
        torch.testing.assert_close(v,r)
        torch.testing.assert_close(torch.autograd.grad(v,s)[0],torch.autograd.grad(r,s)[0])
