import itertools
import unittest

import numpy as np


class TestTrajectorySigns(unittest.TestCase):
    def test_exact_two_level_decomposition(self):
        e = np.array([[1.,3.],[2.,-1.],[-2.,4.],[1.,1.],[-1.,0.]])
        ids = np.array([0,0,1,2,2])
        groups = np.stack([e[ids == i].sum(0) for i in range(3)])
        def energy(x):
            return np.sum(np.square(x))
        estimates = [energy((e*np.array(sign)[ids,None]).sum(0))
                     for sign in itertools.product((-1,1), repeat=3)]
        t, h, n = energy(e), np.mean(estimates), energy(e.sum(0))
        self.assertAlmostEqual(h, energy(groups))
        self.assertAlmostEqual(n/t, (h/t)*(n/h))
        self.assertAlmostEqual(n-t, (h-t)+(n-h))


if __name__ == '__main__':
    unittest.main()
