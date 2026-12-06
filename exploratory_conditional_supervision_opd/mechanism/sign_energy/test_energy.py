import itertools
import math
import unittest

import torch


class SignEnergyTest(unittest.TestCase):
    def test_native_weighted_token_derivatives(self):
        rng = torch.Generator().manual_seed(17)
        theta = torch.randn(4, 3, generator=rng, dtype=torch.float64, requires_grad=True)
        states = torch.randn(5, 4, generator=rng, dtype=torch.float64)
        logp = (states @ theta).log_softmax(-1)
        weights = torch.tensor([.1, 0., .3, .2, .4], dtype=torch.float64)
        advantage = torch.randn(5, 3, generator=rng, dtype=torch.float64)
        loss = ((logp - logp.detach()).exp() * advantage).sum(-1) * weights
        def grad(loss_scalar):
            return torch.autograd.grad(loss_scalar, theta, retain_graph=True)[0]
        known = sum(grad(row).square().sum().item() for row in loss)
        draws = []
        for sign in itertools.product((-1, 1), repeat=5):
            draws.append(grad(loss @ loss.new_tensor(sign)).square().sum().item())
        self.assertTrue(math.isclose(sum(draws)/len(draws), known, rel_tol=1e-13))


if __name__ == '__main__':
    unittest.main()
