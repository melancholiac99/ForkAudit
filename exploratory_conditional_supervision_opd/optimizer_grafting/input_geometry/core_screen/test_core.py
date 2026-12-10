import unittest
import torch
from check import cutoff, row_mask, split_direction


class Protection(unittest.TestCase):
    def test_masks_budget_and_fallback(self):
        z=torch.tensor([[2.,-2.,1.],[0.,0.,0.],[1.,0.,0.]])
        d=torch.tensor([[0.,1.,7.],[2.,3.,4.],[1.,1.,1.]])
        mask=row_mask(z)
        self.assertEqual(mask.tolist(),[[True,False,False],[False,False,False],[True,False,False]])
        self.assertEqual(cutoff(z),(2.,1,1))
        for copy in (True,False):
            u=split_direction(z,d,mask,copy)
            for group in (mask,~mask):
                torch.testing.assert_close((u*group).norm(dim=1),(z*group).norm(dim=1))
            torch.testing.assert_close(u[mask],z[mask])
