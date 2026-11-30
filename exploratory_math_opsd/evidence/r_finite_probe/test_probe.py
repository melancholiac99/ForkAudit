import unittest
import torch
from probe import rows


class Gradients(unittest.TestCase):
    def test_reference_autograd(self):
        rng=torch.Generator().manual_seed(42)
        # Include an empty set row and a restored dynamic token.
        q,b,s=[torch.randn(16,13,generator=rng,dtype=torch.double) for _ in range(3)]
        q[0]=s[0];b[0]=s[0]
        z=rows([v*1.1 for v in (q,b,s,s)])
        for i in range(len(s)):
            v=s[i].clone().requires_grad_()
            lp=v.log_softmax(0);p=lp.exp()
            lq=q[i].log_softmax(0);qq=lq.exp()
            A=(qq*(lq-lp.detach())>.05);U=~A
            assert U.any()
            k=qq*(lq-lp)
            orig=k.clamp(max=.05).sum()
            dr=-torch.autograd.grad(orig,v,retain_graph=True)[0]
            if A.any():
                bb=p[A].sum(); b0=b[i].softmax(0)[A].sum()
                goal=b0*.5
                cond=(qq[U]*(qq[U].log()-qq[U].sum().log()-lp[U]+p[U].sum().log())).sum()
                group=2*qq[U].sum()*(goal*(goal.log()-bb.log())+(1-goal)*((1-goal).log()-p[U].sum().log()))
                df=-torch.autograd.grad(cond+group,v)[0]
                self.assertAlmostEqual(z['cos100'][i],torch.nn.functional.cosine_similarity(dr,df,dim=0).item(),places=10)
                self.assertAlmostEqual(z['cF100'][i],(2*qq[U].sum()*(bb-.5*b0)).item(),places=12)
        self.assertEqual(z['initial_gradient_error'].max(),0)

if __name__=='__main__':unittest.main()
