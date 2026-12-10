import unittest
import torch
from budgets import distribution, row_direction


class TestRowBudget(unittest.TestCase):
    def test_rows(self):
        m = torch.tensor([[1.,2.],[2.,-1.],[0.,0.]])
        full = m @ torch.tensor([[3.,1.],[1.,1.]])
        row = row_direction(m, full)
        torch.testing.assert_close(distribution(row), distribution(m))
        torch.testing.assert_close(torch.nn.functional.normalize(row), torch.nn.functional.normalize(full))
        torch.testing.assert_close(row_direction(m, 2*m), m)
