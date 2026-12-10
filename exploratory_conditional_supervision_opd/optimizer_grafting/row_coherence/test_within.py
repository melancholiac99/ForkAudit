import unittest
import torch
from within import hybrid


class FactorialTests(unittest.TestCase):
    def test_assign_sorted_amplitudes_at_requested_ranks(self):
        graft=torch.tensor([[0.,3.,-4.],[0.,0.,0.]])
        adam=torch.tensor([[0.,4.,-3.],[0.,0.,0.]])
        perm=torch.tensor([2,0,1])
        rng=torch.Generator().manual_seed(7)
        for shape,order,expected in [('G','G',graft),('A','A',adam),('G','A',adam),('A','G',graft)]:
            torch.testing.assert_close(hybrid(graft,adam,shape,order,perm,rng),expected)
        out=hybrid(graft,adam,'G','random',perm,rng)
        torch.testing.assert_close(out.abs().sort(1).values,graft.abs().sort(1).values)
        self.assertTrue(torch.equal(out.sign(),graft.sign()))
