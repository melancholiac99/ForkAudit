import unittest
import torch
from run_fixed import feedback, source


class TestSampledHead(unittest.TestCase):
    def test_native_loss_gradient(self):
        torch.manual_seed(9)
        x,y=torch.randn(9,4),torch.randn(9,4)
        w,t=torch.randn(24,4),torch.randn(24,4)
        grad,c=source(x,y,w,t)
        old,ix,adv=feedback(x,y,w,t)
        current=w.clone().requires_grad_()
        lp=(x@current.T).double().log_softmax(1)
        ratio=(lp.gather(1,ix)-old.gather(1,ix)).exp()
        loss = (ratio*adv.detach()).sum(1).mean()
        (-loss).backward()
        torch.testing.assert_close(grad,current.grad)
        torch.testing.assert_close(c,x.double().T@x.double()/len(x))


if __name__=='__main__':unittest.main()
