import unittest
import torch
from analyze import raw_targets, remove_affine, ranking


class RecoveryTest(unittest.TestCase):
    def test_temperature_and_offset(self):
        z = torch.randn(3,7,16,dtype=torch.float64,generator=torch.Generator().manual_seed(11))
        w = z.softmax(-1)
        for scale in (0.,-.4,2.1):
            v = remove_affine(scale*z+1.7,z,w)
            self.assertLess(v.abs().max().item(),1e-12)
        tied = torch.zeros_like(z)
        expected = z-z.mean(-1,keepdim=True)
        torch.testing.assert_close(remove_affine(z,tied,tied.softmax(-1)), expected)

    def test_matches_residual_in_logit_units(self):
        gen=torch.Generator().manual_seed(23)
        z,t=torch.randn(2,4,5,16,dtype=torch.float64,generator=gen)
        w=z.softmax(-1)
        r, strict, _=raw_targets(z,t,z-7,t-10,w)
        torch.testing.assert_close(remove_affine(r/w,z,w),remove_affine(t-z,z,w))
        for vector in (z,torch.ones_like(z),w):
            self.assertLess((strict*vector).sum(-1).abs().max().item(),1e-12)

    def test_ranking_ties(self):
        z = torch.zeros(1,1,16,dtype=torch.float64)
        t = torch.arange(16,dtype=torch.float64).reshape_as(z)
        out = ranking(z,t,t)
        self.assertEqual(out['close_pairs'].item(),120)
        self.assertEqual(out['close_gained'].item(),60)

if __name__ == '__main__':
    unittest.main()
