import unittest
import numpy as np
import torch
from audit import components


class Visibility(unittest.TestCase):
    def test_threshold_and_cumulative_master(self):
        old=torch.tensor([1.,1.,1.])
        new=torch.tensor([1.,1.+1/1024,1.+5/1024])
        v=components(old,new)
        np.testing.assert_equal(v[:3],[3,2,1])
        self.assertEqual(v[4]/v[3],25/26)
        self.assertEqual(v[6],(1/128)**2)
        a=torch.tensor([1.+3/1024])
        b=torch.tensor([1.+5/1024])
        self.assertEqual(components(a,b)[2],1)
