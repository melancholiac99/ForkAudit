import unittest
import torch
from objectives import gap,project,clipped

class FrozenObjectives(unittest.TestCase):
    def test_temperature_and_shift(self):
        z=torch.tensor([[.1,.4,-.7],[-.4,.2,.6]],dtype=torch.float64)
        self.assertLess(float(project(2*z+4,z).abs().max()),1e-13)
        target=z.flip(1); move=.14*target
        r={'pairs':torch.tensor([[0,0,1],[1,1,2]])}
        residual=gap(project(target-z,z),r)-gap(project(move,z),r)
        torch.testing.assert_close(residual,gap(project(target-z-move,z),r))

    def test_true_finite_loss_gradient(self):
        z=torch.tensor([[3.,.2,1.,4.]],dtype=torch.float64)
        w=torch.tensor([[.3,1.,-1.,.2]],dtype=torch.float64)
        p=torch.tensor(.04,requires_grad=True,dtype=torch.float64)
        def objective(t):
            d=project(t*w,z)
            return -((d[:,0]-d[:,1]-.5)**2).mean()/2
        analytic=torch.autograd.grad(objective(p),p)[0]
        finite=(objective(p+1e-6)-objective(p-1e-6))/2e-6
        torch.testing.assert_close(analytic,finite)
        a=torch.tensor([.1,-.2])
        torch.testing.assert_close(clipped(torch.zeros(2),a),a)
