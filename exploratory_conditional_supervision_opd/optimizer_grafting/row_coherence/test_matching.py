import unittest
import numpy as np
import torch
from dose import budgets
from run import match


class MatchingTests(unittest.TestCase):
    def test_equal_energy_and_chord(self):
        s=torch.tensor([2.,1.,1.1,3.],dtype=torch.float64)
        f=budgets(s,[[0,1,2]],'far')
        n=budgets(s,[[0,1,2]],'near')
        torch.testing.assert_close(f.norm(),s.norm())
        torch.testing.assert_close(n.norm(),s.norm())
        torch.testing.assert_close((f-s).norm(),(n-s).norm())
        torch.testing.assert_close(f[2:],s[2:])
        torch.testing.assert_close(n[1],s[1])

    def test_disjoint_and_caliper(self):
        z=dict(ids=np.arange(4),count=np.array([10,12,11,120]),cover=np.ones((2,4))*4,
               energy=np.ones(4),budget=np.array([2.,1.,1.1,1.01]),cosine=np.array([.7,.2,.72,.25]))
        self.assertEqual(match(z),[[0,1,2]])
