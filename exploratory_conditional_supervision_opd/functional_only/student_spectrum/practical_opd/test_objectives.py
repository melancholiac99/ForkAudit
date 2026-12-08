import unittest
import torch
from objectives import signal

class Objectives(unittest.TestCase):
    def test_against_differentiated_losses(self):
        torch.manual_seed(120)
        z=torch.randn(3,11,dtype=torch.double,requires_grad=True)
        l=z.log_softmax(1)
        t=torch.randn_like(z).log_softmax(1).detach()
        ids=t.topk(4,1).indices
        for method in ("full","ta","normalized"):
            a,b=l,t
            if method!="full":
                a,b=l.gather(1,ids),t.gather(1,ids)
                if method=="ta":
                    a=torch.cat([a,l.scatter(1,ids,-torch.inf).logsumexp(1,keepdim=True)],1)
                    b=torch.cat([b,t.scatter(1,ids,-torch.inf).logsumexp(1,keepdim=True)],1)
                else:
                    a,b=a.log_softmax(1),b.log_softmax(1)
            grad=torch.autograd.grad((a.exp()*(b-a)).sum(),z,retain_graph=True)[0]
            torch.testing.assert_close(grad,signal(method,l,t,ids))
        avg=sum(l[:,j:j+1].exp()*signal("st",l,t,ids,torch.full((3,1),j,dtype=torch.long)) for j in range(11))
        torch.testing.assert_close(avg,signal("full",l,t,ids))
if __name__=="__main__":
    unittest.main()
