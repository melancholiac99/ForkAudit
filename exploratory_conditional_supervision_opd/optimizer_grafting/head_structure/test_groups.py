import unittest
import torch
from head_intervention import grouped


class TestGroups(unittest.TestCase):
    def test_native_and_random_partitions(self):
        g = torch.tensor([[0., 0., 0.], [1., -3., 2.]])
        a = g.sign()
        order = torch.tensor([0, 3, 2, 4, 1, 5], dtype=torch.int32)
        for axis, width in (("row", 3), ("column", 2)):
            for permutation in (None, order):
                out = grouped(g, a, axis, permutation)
                if permutation is None:
                    gv, av, ov = (v if axis == "row" else v.T for v in (g,a,out))
                else:
                    gv, av, ov = (v.flatten()[permutation].view(-1,width) for v in (g,a,out))
                torch.testing.assert_close(ov.norm(dim=1), gv.norm(dim=1))
                torch.testing.assert_close((ov*av).sum(1), ov.norm(dim=1)*av.norm(dim=1))
