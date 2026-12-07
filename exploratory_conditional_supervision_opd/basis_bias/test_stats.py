import itertools
import unittest
import numpy as np
from summarize import bias,describe


class BiasTest(unittest.TestCase):
    def test_random_direction_is_not_bias(self):
        vectors=np.eye(8)
        stats=describe(vectors@vectors.T,1.)
        self.assertEqual(stats['systematic_relative_mse']['estimate'],0)
        self.assertEqual(stats['naive_mean_relative_mse']['estimate'],1/8)
        self.assertEqual(stats['basis_variance_over_reference']['estimate'],1)

    def test_signed_denominator(self):
        e=np.random.default_rng(4).normal(size=(8,3,5))
        exact=sum(bias(v@v.T) for v in e.transpose(1,0,2))
        signed=[]
        for s in itertools.product((-1,1),repeat=3):
            v=np.einsum('i,sij->sj',s,e)
            signed.append(bias(v@v.T))
        self.assertAlmostEqual(exact,np.mean(signed))


if __name__=='__main__':
    unittest.main()
