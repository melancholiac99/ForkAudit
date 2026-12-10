import sys
import unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from history_control import history_shift, contrasts


class HistoryTest(unittest.TestCase):
    def test_preserves_present_term_and_age_weights(self):
        curr=torch.tensor([[11.,23.]])
        grads=[torch.tensor([[float(i),-2.*i]]) for i in (1,2,3)]
        inv=[torch.diag(torch.tensor([float(i+10),i*.1])) for i in (1,2,3)]
        out=history_shift(curr,inv,grads.__getitem__,.9,1)
        expected=curr+.9**3*(grads[0]@inv[1])+.9**2*(grads[1]@inv[2])+.9*(grads[2]@inv[0])
        torch.testing.assert_close(out,expected)
        torch.testing.assert_close(curr,torch.tensor([[11.,23.]]))
        with self.assertRaises(ValueError):history_shift(curr,inv,grads.__getitem__,.9,3)

    def test_average_of_scored_placebos(self):
        arms={n:{'observations':[[g,1,2,3],[g,1,2,3]]} for n,g in
              [('paired',6),('current',1),('joint',5),('shift_plus',2),('shift_minus',4)]}
        np.testing.assert_allclose(contrasts(arms,'paired','current','joint')['mean_shuffle'],[3,3,3])


if __name__=='__main__':unittest.main()
