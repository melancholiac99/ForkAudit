"""Exact small-population checks of the frozen projection and probe estimator."""
import itertools
import unittest
import numpy as np


class CalibrationTest(unittest.TestCase):
    def test_entropy_advantage(self):
        logp=np.linspace(-6,2,16)
        w=np.exp(logp)/sum(np.exp(logp))
        entropy=lambda z: -sum((p:=np.exp(z)/sum(np.exp(z)))*np.log(p))
        h=w*(-np.log(w)+w@np.log(w))
        np.testing.assert_allclose(h.sum(),0.,atol=1e-14)
        derivative=np.array([(entropy(logp+1e-5*b)-entropy(logp-1e-5*b))/2e-5 for b in np.eye(16)])
        np.testing.assert_allclose(h,derivative,atol=1e-9)

    def test_trajectory_probe(self):
        rng=np.random.default_rng(42)
        errors=rng.normal(size=(8,13))
        r=errors.sum(0)
        u=rng.normal(size=13)
        rr=r@r
        uu=u@u
        ru=r@u
        oracle=ru/uu
        coefs=[]
        for indices in itertools.combinations(range(8),2):
            sample=4*errors[list(indices)].sum(0)
            a=(sample@u)/uu
            coefs.append(a)
            actual=1-np.linalg.norm(r-a*u)**2/rr
            self.assertAlmostEqual(actual,(2*a*ru-a*a*uu)/rr)
            self.assertLessEqual(actual,oracle*ru/rr+1e-13)
        self.assertAlmostEqual(np.mean(coefs),oracle)


if __name__=='__main__':
    unittest.main()
