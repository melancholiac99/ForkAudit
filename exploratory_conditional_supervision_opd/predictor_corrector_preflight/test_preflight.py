import unittest

import numpy as np

from preflight import design, fit_scale, unit_move


class ReadoutTest(unittest.TestCase):
    def test_gradient_against_dense_difference(self):
        rng = np.random.default_rng(13)
        old = rng.normal(size=(8,4))
        old[0] = 0
        point = rng.normal(size=old.shape)
        ids = np.array([[0,1,2,i+3] for i in range(8)])
        row = np.arange(8)
        coef, inv, n = design(old, ids, (row, row%4, (row+1)%4))
        fit = row < 5
        signal = rng.normal(size=8)
        got = unit_move(coef*point, inv, n, signal, fit)
        def objective(g):
            shift = (coef*point*g[inv]).sum(1)
            return -np.square(signal[fit]-shift[fit]).sum()/2
        step = np.eye(n)*1e-5
        grad = np.array([(objective(s)-objective(-s))/2e-5 for s in step])
        np.testing.assert_allclose(got,(grad/np.linalg.norm(grad))[inv],atol=1e-9)
        altered = signal.copy()
        altered[~fit] += 1e5
        np.testing.assert_array_equal(got,unit_move(coef*point,inv,n,altered,fit))

    def test_nonnegative_calibration(self):
        x = np.arange(1.,9.)
        cal = x<5
        self.assertEqual(fit_scale(-x,x,cal),0.)
        self.assertEqual(fit_scale(x,x*0,cal),0.)
        target = 2*x
        target[~cal] += 1e6
        self.assertEqual(fit_scale(target,x,cal),2.)


if __name__ == '__main__':
    unittest.main()
