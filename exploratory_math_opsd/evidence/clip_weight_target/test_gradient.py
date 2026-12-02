import ast
from pathlib import Path
import unittest
import torch
import torch.nn.functional as F
from objective import objective, T, CORNERS


def historical():
    source=Path('/mnt/data/ForkAudit/math-opsd/source/opsd_trainer.py').read_text()
    f=next(f for f in ast.walk(ast.parse(source)) if isinstance(f,ast.FunctionDef) and f.name=='generalized_jsd_loss')
    f.decorator_list=[]
    ns={'torch':torch,'F':F}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),f],type_ignores=[])),'historical','exec'),ns)
    return ns[f.name]


class TestCorners(unittest.TestCase):
    def test_all(self):
        torch.manual_seed(42)
        s=torch.randn(4,8,19,dtype=torch.float64,requires_grad=True)
        t=torch.randn_like(s,requires_grad=True)
        lab=torch.zeros((4,8),dtype=torch.long);lab[:,0]=-100
        p,q=[(v.detach()/T).softmax(-1) for v in (s,t)]
        u=q*(q.log()-p.log())<=.05
        Q=(q*u).sum(-1,keepdim=True);qu=q*u/Q
        for arm,d in zip(CORNERS,[q-p,Q*(q-p),qu-p,Q*(qu-p)]):
            row=objective(s,t,arm); val=row[lab!=-100].mean()
            g,gt=torch.autograd.grad(val,(s,t),allow_unused=True)
            self.assertIsNone(gt)
            torch.testing.assert_close(-g,d*(lab!=-100).unsqueeze(-1)/(T*(lab!=-100).sum()))
            if arm in ('R','Noclip'):
                ref=historical()(s,t,labels=lab,beta=0,temperature=T,token_clip=.05 if arm=='R' else None)
                torch.testing.assert_close(g,torch.autograd.grad(ref,s)[0])
        for a,b in [('Noclip','R-WeightOnly'),('R','R-TargetOnly')]:
            x,y=[torch.autograd.grad(objective(s,t,k).sum(),s)[0] for k in (a,b)]
            torch.testing.assert_close(F.cosine_similarity(x,y,dim=-1),torch.ones_like(Q.squeeze(-1)))
    def test_boundaries(self):
        s=torch.tensor([[0.,0.,0.],[0.,0.,0.]],requires_grad=True)
        t=torch.tensor([[0.,0.,0.],[0.,-90.,-91.]])
        for arm in CORNERS:
            rows,m=objective(s,t,arm,True)
            self.assertEqual(rows[0].item(),0.)
            self.assertEqual(m[0,0].item(),0)
            self.assertLess(m[1,1].item(),1e-6)
            self.assertTrue(torch.isfinite(torch.autograd.grad(rows.sum(),s)[0]).all())
            self.assertFalse(objective(s,t*float('nan'),arm).isfinite().all())
if __name__=='__main__': unittest.main()
