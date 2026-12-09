import unittest

import numpy as np

from selection import fit, value


class BlockSelectionTest(unittest.TestCase):
    def test_signed_objectives_and_global_certificate(self):
        rng = np.random.default_rng(20261209)
        a, t = rng.normal(size=(2, 23))
        c = rng.uniform(0, 1, len(a))
        b = c*a + np.sqrt(1-c*c)*t
        stats = np.column_stack([a, b, c, np.hypot(a, t)])
        opt, shared, s = fit(stats)
        grid = np.linspace(0, 1, 20001)
        curve = value(a[:, None], b[:, None], c[:, None], grid)
        np.testing.assert_allclose(value(a,b,c,opt), curve.max(1), atol=2e-8)
        self.assertGreaterEqual(s['S1_upper'] + 1e-10, curve.sum(0).max())
        self.assertAlmostEqual(s['S1'], value(a,b,c,shared).sum())
        self.assertLessEqual(s['S1'], s['S2'] + 1e-10)
        self.assertLessEqual(s['S2'], s['S3'] + 1e-10)

    def test_equal_directions_and_empty_blocks(self):
        opt, shared, _ = fit([[0,0,0,0], [1,1,1,1]])
        np.testing.assert_array_equal(opt, [0,0])
        self.assertAlmostEqual(value(1,1,1,shared), 1)


if __name__ == '__main__':
    unittest.main()
